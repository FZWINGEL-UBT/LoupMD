#pragma once
// Included after the shared Gate1 Cartesian, harmonic and CSR primitives.
#include "f4_base.cuh"
#include "f4_radial.cuh"
#include "f4_moments.cuh"
#include "f4_ridge.cuh"
#include "f4_features.cuh"
#include "f4_dense.cuh"
#include "f4_descriptor.cuh"

namespace loup_f::f4 {

// Draw the same coordinates of common matrices across all ablations: changing
// the number of radial outputs must not perturb the MLP or common radial rows.
template<class R> std::vector<R> initial(Plan a,uint64_t seed) {
    const Layout l=Layout::make(a);
    std::vector<R> p(l.total,0);
    Rng64 rng(seed);
    auto fill=[&](int at,int rows,int cols,double sigma,int pitch=0) {
        for (int i=0;i<rows;++i) for (int j=0;j<std::max(cols,pitch);++j) {
            double draw=rng.normal();
            if (j<cols) p[at+i*cols+j]=R(sigma*draw);
        }
    };
    fill(l.emb,a.s,48,1); fill(l.priorW,31,48,.25);
    fill(l.left,48,16,1/std::sqrt(48.)); fill(l.right,48,16,1/std::sqrt(48.));
    fill(l.base,24,a.channels(),.2,36); fill(l.mode,16*24,a.channels(),.5,36);
    const double scale=1/std::sqrt(128.);
    fill(l.wx,128,128,scale); fill(l.we,48,128,1/std::sqrt(48.));
    fill(l.wh,128,128,scale);
    for (int at:{l.read1,l.read2}) {
        fill(at,1,128,scale);
        for (int h=1;h<a.heads;++h) std::copy_n(p.data()+at,128,p.data()+at+h*128);
    }
    if (a.bridge()) {
        fill(l.wy,128,128,scale); fill(l.wc,128,a.context(),scale,24);
        for (int k=0;k<l.total-l.qgain;++k) p[l.qgain+k]=R(k<16?1:k<24?.5:.25);
    }
    return p;
}

__global__ inline void extend_species(int n,int nt,int s,const int* sp,int* z) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<nt) z[i]=i<n ? sp[i] : (i-n)%s;
}

// E0 + screened core are restored by the same caller that removed them
// from TRAIN labels. Only the learned energy and its isolated reference
// are differentiated here. denergy=(1,dL/dE); the scalar loss contraction
// for a weight is the tangent of its adjoint, not its primal component.
template<bool PerAtom,class N,class R,class Out>
__global__ void finish_sites(Batch<N,R> b,Tape<N> t,int shift,const N* iso,
        const Dual<R>* seed,const int* invalid,Out* energy) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=b.n) return;
    const int j=b.head(i)*b.species+b.sp[i];
    if constexpr(std::is_same_v<N,R>) {
        t.denergy[i]=R(1);
        const Out e=*invalid ? Out(NAN) : Out(t.energy[i]-iso[j]+b.p[shift+j]);
        if constexpr(PerAtom) energy[i]+=e;
        else atomicAdd(energy+b.frame[i],e);
    } else {
        const N v=seed[b.frame[i]];
        t.denergy[i]=v;
        atomic_add_num(t.denergy+b.n+j,-v);
        atomic_add_pgrad(b.gp+shift+j,v);
    }
}

template<class R> __global__ void edge_tangent(int ne,const int* src,const int* dst,
        const int* frames,const R* disp,const R* u,const R* U,Dual<R>* x) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e<ne) load_edge_d(e,src[e],dst[e],frames[e],disp,u,U,x[3*e],x[3*e+1],x[3*e+2]);
}

// One high-water arena. No edge-by-angular-product tape. The scalar and
// mixed passes reuse the same storage, including all site and solve arrays.
template<class N> struct Buffers {
    Tape<N> t{};
    size_t count=0,adj=0;
    Buffers(Plan a,size_t n,size_t nt,size_t edges,N* pool) {
        auto take=[&](size_t k) {
            N* row=pool && k ? pool+count : nullptr;
            count+=k;
            return row;
        };
        const size_t msg=a.bridge()?n*82:0, ctx=a.bridge()?nt*8:0;
        const size_t trans=a.angular()?n*8:0,packet=a.bridge()?edges*8:0;
        const size_t gram=a.ridge()?n*(a.align()?136:36):0;
        const size_t response=a.ridge()?edges*17:0;
        t.mom=take(n*183); t.ridge=take(response); t.K=take(gram);
        t.solve=take(a.ridge()?n*(a.align()?233:161):0);
        t.x=take(nt*128); t.y=take(a.bridge()?nt*128:0);
        t.h=take(nt*128); t.z=take(nt*128); t.hpre=take(nt*128); t.zpre=take(nt*128);
        t.c=take(ctx); t.vqw=take(trans*2); t.vq=take(trans);
        t.packet=take(packet); t.msg=take(msg); t.energy=take(nt);
        adj=count;
        t.denergy=take(nt); t.dmom=take(n*183); t.dridge=take(response); t.dK=take(gram);
        t.dx=take(nt*128); t.dy=take(a.bridge()?nt*128:0);
        t.dh=take(nt*128); t.dz=take(nt*128);
        t.dc=take(ctx); t.dvqw=take(trans*2); t.dvq=take(trans);
        t.dpacket=take(packet); t.dmsg=take(msg);
    }
};

template<class R> class Engine {
    Plan a{};
    Layout l{};
    void* work=nullptr;
    size_t bytes=0;
    R *prior=nullptr,*coeff=nullptr,*dcoeff=nullptr,*frozen=nullptr;
    int *z=nullptr;
    facto::Pairs pairs{};
    facto::Geo<R> graph{};
    int refs() const { return a.s*a.heads; }
    void reserve(int n,int nt,int cap,bool mixed) {
        if (n<0 || nt<1 || nt>INT_MAX/233 || cap<0 || cap>INT_MAX/17)
            throw std::invalid_argument("Cavity: invalid atom or edge dimensions");
        size_t rows=Buffers<R>(a,n,nt,cap,nullptr).count;
        const size_t topo=nt+2*size_t(n)+3+cap;
        const size_t need=sizeof(R)*((mixed?2:1)*rows+6*size_t(cap))+sizeof(int)*topo;
        if (need>bytes) {
            if (work) LFG1_CUDA_CHECK(cudaFree(work));
            work=nullptr; bytes=0;
            LFG1_CUDA_CHECK(cudaMalloc(&work,need));
            bytes=need;
        }
        // Topology survives switching between primal and dual instantiations.
        z=reinterpret_cast<int*>(static_cast<char*>(work)+bytes)-topo;
        pairs.ptr=z+nt; pairs.rev=pairs.ptr+n+1; pairs.prefix=pairs.rev+cap;
    }
    template<class N> Batch<N,R> batch(int n,int nt,int cap,const int* sp,const int* frame,
            const int* heads,const R* p,R* gp) const {
        return {n,nt,cap,sp,graph.ptr,graph.dst,graph.rev,frame,heads,p,prior,
                gp,coeff,dcoeff,nullptr,nullptr,a.s};
    }
    // Reuse the proven reciprocal-image matcher; no unordered pair numbering
    // is required for ordered radial tables or for the directed bridge.
    template<class D> void topology(int n,int nt,int cap,const int* row,const int* dst,
            const D* displacement,cudaStream_t st) {
        graph={}; graph.n=n; graph.nt=nt; graph.cap=cap;
        graph.ptr=row; graph.dst=dst; graph.rev=pairs.rev;
        LFG1_CUDA_CHECK(cudaMemsetAsync(pairs.prefix+n+1,0,sizeof(int),st));
        facto::partners<<<(n+3)/4,128,0,st>>>(n,row,dst,displacement,pairs);
    }
    template<class N> void zero_iso(const Batch<N,R>& b,const Tape<N>& t) const {
        const size_t start=size_t(b.n)*128,len=(b.nt-b.n)*128*sizeof(N);
        LFG1_CUDA_CHECK(cudaMemsetAsync(t.x+start,0,len));
        if (a.bridge()) LFG1_CUDA_CHECK(cudaMemsetAsync(t.y+start,0,len));
    }
public:
    R* disp=nullptr;
    Engine()=default;
    // Borrow only between an energy-only packed evaluation and the next
    // invocation. Force and mixed evaluations reuse forward scratch.
    Tape<R> primal_tape() const {
        return Buffers<R>(a,graph.n,graph.nt,graph.cap,static_cast<R*>(work)).t;
    }
    Engine(const Engine&)=delete;
    Engine& operator=(const Engine&)=delete;
    ~Engine() { release(); }
    void release() {
        if (work) cudaFree(work);
        if (prior) cudaFree(prior);
        if (coeff) cudaFree(coeff);
        if (dcoeff) cudaFree(dcoeff);
        if (frozen) cudaFree(frozen);
        work=nullptr; bytes=0; prior=coeff=dcoeff=frozen=disp=nullptr;
    }
    void init(const Vocab& v,int variant) {
        a={v.S,v.n_heads,variant}; l=Layout::make(a);
        std::vector<R> tab(a.s*31);
        for (int k=0;k<a.s;++k)
            if (!radial_prior(v.sp_z[k],tab.data()+31*k))
                throw std::invalid_argument("Cavity: unsupported atomic number");
        LFG1_CUDA_CHECK(cudaMalloc(&prior,tab.size()*sizeof(R)));
        LFG1_CUDA_CHECK(cudaMemcpy(prior,tab.data(),tab.size()*sizeof(R),cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMalloc(&coeff,a.coeff_count()*sizeof(R)));
    }
    // Fixed-weight deployment: compile all ordered splines and reference
    // energies before graph capture. No species padding in a moving MD step.
    void freeze(const R* p) {
        const int nr=refs();
        reserve(0,nr,0,false);
        auto b=batch<R>(0,nr,0,z,nullptr,nullptr,p,nullptr);
        Tape<R> t=Buffers<R>(a,0,nr,0,static_cast<R*>(work)).t;
        LFG1_CUDA_CHECK(cudaMalloc(&frozen,nr*sizeof(R)));
        extend_species<<<(nr+127)/128,128>>>(0,nr,a.s,nullptr,z);
        zero_iso(b,t);
        compile_radial<false>(a,l,b,nullptr);
        local<false>(a,l,b,t,nullptr);
        readout<false>(a,l,b,t,nullptr);
        LFG1_CUDA_CHECK(cudaMemcpy(frozen,t.energy,nr*sizeof(R),cudaMemcpyDeviceToDevice));
    }
    void rebuild(int n,int cap,const int* row,const int* dst,const int* shifts,cudaStream_t st) {
        reserve(n,n,cap,false);
        disp=static_cast<R*>(work)+Buffers<R>(a,n,n,cap,nullptr).count;
        topology(n,n,cap,row,dst,shifts,st);
    }
    template<bool PerAtom,class N,class Out> void run(Batch<N,R> b,const Dual<R>* seeds,
            Out* E,Out* F,Out* W,bool reverse,cudaStream_t st) {
        constexpr bool mixed=!std::is_same_v<N,R>;
        Buffers<N> w(a,b.n,b.nt,b.cap,static_cast<N*>(work));
        const auto& t=w.t;
        const N* iso=t.energy+b.n;
        if constexpr(PerAtom) iso=frozen;
        else zero_iso(b,t);
        if (reverse) {
            LFG1_CUDA_CHECK(cudaMemsetAsync(t.denergy,0,(w.count-w.adj)*sizeof(N),st));
            if constexpr(mixed)
                LFG1_CUDA_CHECK(cudaMemsetAsync(dcoeff,0,(a.coeff_count()-80*a.s)*sizeof(R),st));
            else {
                b.dd=static_cast<R*>(work)+w.count+size_t(3)*b.cap;
                LFG1_CUDA_CHECK(cudaMemsetAsync(b.dd,0,3*size_t(b.cap)*sizeof(R),st));
            }
        }
        moments<false>(a,l,b,t,st);
        if (a.ridge()) ridge<false>(a,l,b,t,st);
        features<false>(a,l,b,t,st);
        local<false>(a,l,b,t,st);
        if (a.bridge()) {
            if (a.angular()) project<false>(a,l,b,t,st);
            bridge<false>(a,l,b,t,st);
            post<false>(a,l,b,t,st);
        }
        readout<false>(a,l,b,t,st);
        finish_sites<PerAtom><<<(b.n+127)/128,128,0,st>>>(b,t,l.shift,iso,seeds,pairs.prefix+b.n+1,E);
        if (!reverse) return;
        readout<true>(a,l,b,t,st);
        if (a.bridge()) {
            post<true>(a,l,b,t,st);
            bridge<true>(a,l,b,t,st);
            if (a.angular()) project<true>(a,l,b,t,st);
        }
        local<true>(a,l,b,t,st);
        features<true>(a,l,b,t,st);
        if (a.ridge()) ridge<true>(a,l,b,t,st);
        moments<true>(a,l,b,t,st);
        if constexpr(mixed) compile_radial<true>(a,l,b,st);
        else {
            // Atom tapes are dead. Use them for the FP64 strain reduction.
            double* partial=static_cast<double*>(work);
            if constexpr(PerAtom) partial=W;
            facto::scatter<R,Out,PerAtom><<<(b.n+3)/4,128,0,st>>>(graph,b.frame,b.d,b.dd,F,partial);
            if constexpr(!PerAtom) facto::virial<<<b.n,192,0,st>>>(b.n,b.frame,partial,W);
        }
    }
    void md(const int* sp,const int* heads,const R* p,double* E,double* F,double* W,cudaStream_t st) {
        auto b=batch<R>(graph.n,graph.n,graph.cap,sp,nullptr,heads,p,nullptr);
        b.d=disp;
        run<true>(b,nullptr,E,F,W,true,st);
    }
    // Mixed follows the matching TRAIN primal on the same stream. The
    // compiler holds no coordinate-dependent state: reuse its exact rows,
    // species indices and reciprocal map once, then pull the rows back once.
    template<bool Mixed> void packed(const DevBatch<R>& data,const R* p,R* gp,const Dual<R>* seeds,
            const R* u,const R* U,R* E,R* F,R* W,bool reverse,bool train=false) {
        const int n=data.N,nt=n+refs(),ne=data.E1,cap=std::max(ne,1);
        if constexpr(!Mixed) {
            reserve(n,nt,cap,train);
            if (train && !dcoeff) LFG1_CUDA_CHECK(cudaMalloc(&dcoeff,a.coeff_count()*sizeof(R)));
            extend_species<<<(nt+127)/128,128>>>(n,nt,a.s,data.atom_sp,z);
            facto::index_rows<<<(n+128)/128,128>>>(n,ne,data.e1_i,pairs.ptr);
            topology(n,nt,cap,pairs.ptr,data.e1_j,data.e1_d,nullptr);
            auto b=batch<R>(n,nt,cap,z,data.atom_fr,data.fr_hd,p,nullptr);
            b.d=data.e1_d;
            compile_radial<false>(a,l,b,nullptr);
            LFG1_CUDA_CHECK(cudaMemsetAsync(E,0,data.B*sizeof(R)));
            run<false>(b,nullptr,E,F,W,reverse,nullptr);
        } else {
            auto b=batch<Dual<R>>(n,nt,cap,z,data.atom_fr,data.fr_hd,p,gp);
            auto* d=static_cast<Dual<R>*>(work)+Buffers<Dual<R>>(a,n,nt,cap,nullptr).count;
            if (ne) edge_tangent<<<(ne+127)/128,128>>>(ne,data.e1_i,data.e1_j,data.e1_fr,data.e1_d,u,U,d);
            b.d=d;
            run<false>(b,seeds,E,F,W,true,nullptr);
        }
    }
};
} // namespace loup_f::f4
