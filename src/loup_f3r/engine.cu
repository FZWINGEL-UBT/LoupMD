#include "device_malloc.cuh"
#include "weights.hpp"
#include "transport.cuh"
#include <limits>

namespace f3r {
namespace detail {
inline void cuda_ok(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string("F3R: ")+cudaGetErrorString(status));
}
struct Buffer {
    void* ptr=nullptr;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    void allocate(size_t n) { if (n) cuda_ok(loup::device_malloc(&ptr,n)); }
    template<class V> auto upload(const V& src) {
        using T=typename V::value_type;
        size_t n=src.size()*sizeof(T);
        allocate(n);
        cuda_ok(cudaMemcpy(ptr,src.data(),n,cudaMemcpyHostToDevice));
        return static_cast<const T*>(ptr);
    }
};
struct Table {
    Buffer rows,terms;
    Routes data{};
    void build(const Couplings& t) { data={rows.upload(t.row),terms.upload(t.terms)}; }
};
// Two static CSR views of the same CG entries. No geometry-dependent
// allocations; the adjoint view indexes paths, the parameter view pairs.
struct MomentTable {
    Buffer rows,terms;
    MomentRoutes data{};
    // Group active sender/harmonic pairs by nonzero count. Every warp
    // streams one contiguous strip per magnetic interaction, with equal
    // lengths in all lanes. Keep parity panels separate for dual FP64.
    void build_send() {
        const auto& t=transport();
        require(t.paths<=moment_threads,"F3R angular path overflow");
        std::vector<std::vector<MomentEntry>> pair(components*81);
        for (int q=0;q<components;++q) for (int j=t.row[q];j<t.row[q+1];++j) {
            auto x=t.terms[j];
            pair[x.a*81+x.b].push_back({q,x.path,x.value});
        }
        // First three offsets delimit the two parity panels. Remaining
        // offsets point to 32-lane strips, each prefixed by pair indices
        // and their common path counts. Negative indices pad a tail warp.
        std::vector<int> row(3);
        std::vector<MomentEntry> records;
        for(int panel=0;panel<2;++panel) {
            for (size_t width=1;width<=components;++width) {
                int lane=0,start=0;
                for(int id=0;id<25*81;++id) {
                    auto& bucket=pair[id+panel*25*81];
                    if (bucket.size()!=width) continue;
                    if (!lane) {
                        start=records.size();
                        row.push_back(start);
                        records.resize(start+(width+1)*32,MomentEntry{-1,0,0});
                    }
                    records[start+lane]={id,int(width),0};
                    for(size_t j=0;j<width;++j) records[start+(j+1)*32+lane]=bucket[j];
                    lane=(lane+1)%32;
                }
            }
            row[panel+1]=row.size()-3;
        }
        data={rows.upload(row),terms.upload(records),t.paths};
    }
    void build(const Couplings& t,int width,bool by_path) {
        int n=by_path ? t.paths : components*width;
        std::vector<int> row(n+1);
        auto pair=[width](Term x){return x.a*width+x.b;};
        auto key=[&](Term x){return by_path ? x.path : pair(x);};
        for (auto x:t.terms) ++row[key(x)+1];
        for (int i=1;i<=n;++i) row[i]+=row[i-1];
        auto index=row;
        std::vector<MomentEntry> entries(t.terms.size());
        for (int q=0;q<components;++q) for (int i=t.row[q];i<t.row[q+1];++i) {
            auto x=t.terms[i];
            entries[index[key(x)]++]={q,by_path ? pair(x) : x.path,x.value};
        }
        data={rows.upload(row),terms.upload(entries),n};
    }
};
template<class T> __global__ void sum_anchor(size_t n,T* dest,const T* src) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) dest[i]+=src[i];
}
} // namespace detail

using namespace detail;
template<class R> struct Engine<R>::Impl {
    Plan plan;
    int nmax,emax,head_count,packet;
    bool dual;
    ProductTable<R,Buffer> local_cg;
    Table cg,bond;
    MomentTable joint_pairs,joint_paths,send_pairs,send_paths;
    PathTape<Buffer> send_tape,joint_tape;
    int tape_capacity=0;
    Buffer offset,core,state,geometry;
    const double* e0;
    const ZblPair* pairs;
    Impl(const Config& cfg,int n,int e,bool mixed):plan(cfg),nmax(n),emax(e),
            head_count(int(cfg.heads.size())),
            packet(cfg.variant==1 ? 0 : (cfg.variant==2 ? 2 : components+1)*cfg.rank),
            dual(mixed),local_cg(mixed) {
        require(n>=0 && e>=0 && n<=std::numeric_limits<int>::max()/3 && e<=std::numeric_limits<int>::max()/3,"invalid F3R capacity");
        const auto& s=plan.s;
        // Bound both training tapes together. Even a large-capacity engine
        // can reuse responses when the actual packed call fits; retain
        // the replay routes only if a larger call is possible.
        if (s.mode>=3) {
            int banks=1+(s.mode==4 || s.mode==6);
            size_t entries=banks*send_count+(s.mode>=5 ? joint_count : 0);
            size_t bytes=3*entries*s.K*sizeof(Dual<float>);
            if (mixed && std::is_same_v<R,float>)
                tape_capacity=std::min(n,int((size_t(1)<<30)/bytes));
            bond.build(transport());
            send_pairs.build_send();
            if (tape_capacity) send_tape.build(transport(),81,send_count,banks,size_t(tape_capacity)*s.K);
            if (mixed && tape_capacity<n) send_paths.build(transport(),81,true);
        }
        if (s.mode>=5) {
            cg.build(product());
            joint_pairs.build(product(),components,false);
            if (tape_capacity) joint_tape.build(product(),components,joint_count,1,size_t(tape_capacity)*s.K);
            if (mixed && tape_capacity<n) joint_paths.build(product(),components,true);
        }
        std::vector<ZblPair> host;
        host.reserve(s.S*s.S);
        for (int a:cfg.species) for (int b:cfg.species) host.push_back(loup_f_g1::make_zbl_pair(a,b,2));
        pairs=core.upload(host);
        e0=offset.upload(cfg.e0);
        // Training writes each forward layer directly into its own atom
        // slice. MD reuses a single slice and recomputes it in reverse.
        int slots=s.mode==1 ? 7 : 10;
        size_t values=size_t(n)*((slots+5)*s.W+10*components*s.K+3*packet);
        if (mixed) values+=size_t(n)*(5*s.W+(s.mode==1 ? 25 : 31)*components*s.K);
        state.allocate(values*(mixed ? sizeof(Dual<R>) : sizeof(R)));
        static_assert(sizeof(Geometry<Dual<R>>)<=2*sizeof(Geometry<R>));
        geometry.allocate(size_t(e)*2*sizeof(Geometry<R>));
    }
    template<class T> void run(Graph g,Params<T> p,Output out,Seeds seeds,cudaStream_t st) {
        constexpr bool mixed=mixed_v<T>;
        const Shape s=plan.s;
        require(g.n>=0 && g.n<=nmax && g.edges>=0 && g.edges<=emax,"graph exceeds F3R capacity");
        require(g.frames>=1 && (g.frames==1 || (g.frame && g.heads)),"invalid packed frame map");
        require(g.heads || (g.head>=0 && g.head<head_count),"bad F3R head index");
        require(!g.n || (g.row && g.xyz && g.species && (!g.edges || g.col)),"incomplete CSR");
        require(p.w && (mixed ? (dual && p.grad) : (out.energy && out.strain && (!g.n || out.force))),"invalid F3R buffers or mixed pass disabled");
        auto zero=[&](auto* ptr,size_t count) {
            if (count) cuda_ok(cudaMemsetAsync(ptr,0,count*sizeof(*ptr),st));
        };
        if constexpr (!mixed) {
            zero(out.energy,g.frames); zero(out.strain,size_t(g.frames)*6); zero(out.force,3*g.n);
        }
        if (!g.n) return;
        const int n=g.n;
        const size_t W=size_t(n)*s.W,P=size_t(n)*components*s.K;
        T* anchor=static_cast<T*>(state.ptr);
        T* adj=anchor+(s.mode==1 ? 7 : 10)*W;
        T* other=adj+W; T* danc=other+W;
        T* scratch=danc+W;
        T* raw=scratch+5*P+W;
        T* fields=raw+3*size_t(n)*packet;
        Scratch<T> z{};
        z.da=scratch; z.db=scratch+P; z.dq=scratch+2*P; z.du=scratch+3*P;
        z.dv=scratch+4*P; z.dy=scratch+5*P;
        auto local_fields=[&](int t) {
            z.a=fields+(dual ? t*(5*P+W) : 0);
            z.b=z.a+P; z.q=z.b+P; z.u=z.q+P; z.v=z.u+P; z.y=z.v+P;
        };
        auto geo=static_cast<Geometry<T>*>(geometry.ptr);
        Geometry<T>* dg=nullptr;
        if constexpr (!mixed) if (g.edges) { dg=geo+g.edges; zero(dg,g.edges); }
        prepare<<<n,64,0,st>>>(g,s,seeds,geo,p.grad);
        dim3 channels(n,(s.H+127)/128),dens(n,(s.channel[5]+127)/128);
        dim3 linear(n,components);
        density<false><<<dens,128,0,st>>>(g,s,p,geo,dg,anchor,adj);
        chiral<false><<<n,64,0,st>>>(s,anchor,adj);
        auto projections=[&](auto reverse,auto message,Local L,Edge E,T* x) {
            constexpr bool rev=decltype(reverse)::value,msg=decltype(message)::value;
            dim3 grid(n,msg && s.mode==2 ? 1 : components);
            project<rev,msg><<<grid,rev ? 64 : 32,0,st>>>(s,p,L,E,x,other,z);
            if constexpr (mixed && rev) project_grad<msg>(st,n,s,p,L,E,x,z);
        };
        auto products=[&](Local L,T* x) {
            projections(std::false_type{},std::false_type{},L,Edge{},x);
            local_product<false>(st,n,s.K,p,local_cg.data,L.quad,z.a,z.b,z.q,z.da,z.db,z.dq);
            local_product<false>(st,n,s.K,p,local_cg.data,L.cubic,z.q,z.a,z.u,z.dq,z.da,z.du);
            local_product<false>(st,n,s.K,p,local_cg.data,L.quartic,z.u,z.b,z.v,z.du,z.db,z.dv);
            mix<<<linear,64,0,st>>>(s,p,L,x,anchor,z);
        };
        // Both modes cache the raw aggregate and effective count. Training
        // also retains both endpoint projections after the six local slices.
        auto message_fields=[&](int stage,Edge E,T* x,bool reverse) {
            z.a=fields+(dual ? 6*(5*P+W)+2*stage*P : 0);
            z.b=z.a+P;
            if (!reverse || !dual) projections(std::false_type{},std::true_type{},Local{},E,x);
            Scratch<T> m=z;
            m.q=raw+size_t(stage)*n*packet;
            m.u=m.q+size_t(n)*(packet-s.K);
            return m;
        };
        size_t blocks=mixed && n<=tape_capacity ? size_t(n)*s.K : 0;
        auto cached=[&](const auto& tape,int stage,int offset,int dynamic) {
            if constexpr (std::is_same_v<T,Dual<float>>) if (blocks) {
                cached_gradient<<<dim3(n,s.K),moment_threads,0,st>>>(s.K,p,offset,dynamic,tape.stage(stage,blocks),z.dq);
                return true;
            }
            return false;
        };
        int b=0;
        T* x=anchor;
        for (int t=0;t<6;++t) {
            Local L=plan.local[t];
            local_fields(t);
            products(L,x);
            refine<false><<<channels,128,0,st>>>(s,p,L,x,x+W,adj,z);
            x+=W;
            if constexpr (!mixed) if (L.energy>=0)
                readout<false><<<n,128,0,st>>>(g,s,p,L,x,adj,t==1 ? e0 : nullptr,out.energy,seeds);
            if (s.mode!=1 && communicate(t)) {
                Edge E=plan.edge[b];
                auto m=message_fields(b,E,x,false);
                if (s.mode==2) send_scalar<false><<<dim3(n,(s.K+127)/128),128,0,st>>>(g,s,p,E,geo,dg,m);
                else send_moments<false><<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,bond.data,send_paths.data,geo,m,send_tape.stage(b,blocks));
                if (E.joint>=0) correlate<false><<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,cg.data,joint_paths.data,geo,m,joint_tape.stage(b,blocks));
                ++b;
                aggregate<false><<<linear,64,0,st>>>(s,p,E,m,x,x+W,adj);
                x+=W;
            }
        }
        zero(adj,W); zero(danc,W);
        auto residual=[&]() { cuda_ok(cudaMemcpyAsync(other,adj,W*sizeof(T),cudaMemcpyDeviceToDevice,st)); };
        for (int t=5;t>=0;--t) {
            if (s.mode!=1 && communicate(t)) {
                Edge E=plan.edge[--b]; x-=W;
                auto m=message_fields(b,E,x,true);
                zero(z.du,size_t(n)*s.K);
                aggregate<true><<<linear,64,0,st>>>(s,p,E,m,x,x+W,adj);
                zero(z.da,2*P);
                if (s.mode==2) send_scalar<true><<<dim3(n,(s.K+127)/128),128,0,st>>>(g,s,p,E,geo,dg,z);
                else {
                    send_pull<<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,send_pairs.data,geo,dg,z);
                    if constexpr (mixed) if (!cached(send_tape,b,E.stat,E.dynamic))
                        send_moments<true><<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,bond.data,send_paths.data,geo,z);
                }
                if (E.joint>=0) {
                    correlate_pull<<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,joint_pairs.data,geo,dg,z);
                    if constexpr (mixed) if (!cached(joint_tape,b,E.joint,-1))
                        correlate<true><<<dim3(n,s.K),moment_threads,0,st>>>(g,s,p,E,cg.data,joint_paths.data,geo,z);
                }
                residual();
                projections(std::true_type{},std::true_type{},Local{},E,x);
                std::swap(adj,other);
            }
            Local L=plan.local[t];
            if (L.energy>=0) readout<true><<<n,128,0,st>>>(g,s,p,L,x,adj,nullptr,nullptr,seeds);
            x-=W;
            local_fields(t);
            if (!dual) products(L,x);
            residual();
            refine<true><<<channels,128,0,st>>>(s,p,L,x,x+W,adj,z);
            gate_reverse(st,n,s,p,L,x,other,x+W);
            mix_reverse(st,n,s,p,L,x,anchor,other,danc,z);
            local_product<true>(st,n,s.K,p,local_cg.data,L.quartic,z.u,z.b,z.v,z.du,z.db,z.dv);
            local_product<true>(st,n,s.K,p,local_cg.data,L.cubic,z.q,z.a,z.u,z.dq,z.da,z.du);
            local_product<true>(st,n,s.K,p,local_cg.data,L.quad,z.a,z.b,z.q,z.da,z.db,z.dq,true);
            projections(std::true_type{},std::false_type{},L,Edge{},x);
            std::swap(adj,other);
        }
        sum_anchor<<<(W+127)/128,128,0,st>>>(W,adj,danc);
        chiral<true><<<n,64,0,st>>>(s,anchor,adj);
        density<true><<<dens,128,0,st>>>(g,s,p,geo,dg,anchor,adj);
        if constexpr (!mixed) forces<<<n,64,0,st>>>(g,s,dg,pairs,out);
        cuda_ok(cudaGetLastError());
    }
};
template<class R> Engine<R>::Engine(const Config& cfg,int n,int e,bool mixed):p(new Impl(cfg,n,e,mixed)) {}
template<class R> Engine<R>::~Engine() { delete p; }
template<class R> void Engine<R>::evaluate(Graph g,const R* w,Output out,cudaStream_t stream) {
    p->template run<R>(g,{w,nullptr},out,{},stream);
}
template<class R> void Engine<R>::mixed(Graph g,const R* w,Seeds seeds,R* grad,cudaStream_t stream) {
    p->template run<Dual<R>>(g,{w,grad},{},seeds,stream);
}
template class Engine<float>;
template class Engine<double>;
} // namespace f3r
