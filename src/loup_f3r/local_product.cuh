#pragma once
#include "geometry.cuh"
namespace f3r::detail {
// Batatia et al., arXiv:2206.07697, sec. 3. Each ordered local CG product
// has independent projections, both parities, and its own learned path map.
// Store each contraction (forward, left, right, path) by destination. The
// first two indices select components; the last is a path or output index.
template<class R> struct alignas(2*sizeof(R)) LocalEntry {
    unsigned code;
    R value;
};
template<class R> struct ProductRows {
    const int* row;
    const LocalEntry<R>* terms;
    int paths;
};
template<class R,class Buffer> struct ProductTable {
    Buffer rows,terms;
    ProductRows<R> data;
    explicit ProductTable(bool mixed) {
        const auto& t=product();
        int count=3*components+(mixed ? t.paths : 0);
        std::vector<int> row(count+1);
        auto visit=[&](auto add) {
            for (int q=0;q<components;++q) for (int i=t.row[q];i<t.row[q+1];++i) {
                auto x=t.terms[i];
                add(q,x.a,x.b,x.path,x.value);
                add(components+x.a,q,x.b,x.path,x.value);
                add(2*components+x.b,q,x.a,x.path,x.value);
                if (mixed) add(3*components+x.path,x.a,x.b,q,x.value);
            }
        };
        visit([&](int dst,int,int,int,double){ ++row[dst+1]; });
        for (int i=1;i<=count;++i) row[i]+=row[i-1];
        std::vector<LocalEntry<R>> entries(row[count]);
        auto index=row;
        visit([&](int dst,int a,int b,int c,double value){
            entries[index[dst]++]={unsigned(a|(b<<8)|(c<<16)),R(value)};
        });
        data={rows.upload(row),terms.upload(entries),t.paths};
    }
};
// A group contracts one row for a common panel of atom/rank pairs. Dynamic
// component lookups are contiguous in shared memory. Half a warp suffices
// for dual FP64, keeping the three-field panel below the 48 KiB limit.
constexpr int product_ranks=8;
constexpr int product_threads=13*32; // four blocks cover the 50 components
template<class T> constexpr int product_lanes=sizeof(T)==16 ? 16 : 32;

template<bool Rev,bool Grad,class T> __global__ void couple(int n,int K,Params<T> p,ProductRows<Real<T>> t,int offset,
        const T* a,const T* b,T* y,T* da,T* db,const T* dy,bool add_b) {
    constexpr int lanes=product_lanes<T>,width=product_ranks,groups=product_threads/lanes;
    constexpr int sides=Rev && !Grad ? 2 : 1;
    const int lane=threadIdx.x%lanes,group=threadIdx.x/lanes;
    const int i=blockIdx.x*(lanes/width)+lane/width,k=blockIdx.z*width+lane%width;
    const size_t base=size_t(i)*components*K+k;
    const bool active=i<n && k<K;
    constexpr int size=lanes*components;
    __shared__ __align__(16) unsigned char storage[(Grad ? 3 : 2)*size*sizeof(T)];
    extern __shared__ __align__(16) unsigned char weights[];
    auto* W=reinterpret_cast<Real<T>*>(weights);
    auto* fields=reinterpret_cast<T*>(storage);

    // da contracts (dy,b), db contracts (dy,a). Only the path pullback
    // needs all three fields, and that pullback does not need the weights.
    const int side=blockIdx.y%sides;
    const T* x=Rev && !Grad ? dy : a;
    const T* z=side ? a : b;
    for (int q=group;q<components;q+=groups) {
        int j=q*lanes+lane;
        fields[j]=active ? x[base+q*K] : T(0);
        fields[size+j]=active ? z[base+q*K] : T(0);
        if constexpr (Grad) fields[2*size+j]=active ? dy[base+q*K] : T(0);
    }
    if constexpr (!Grad) for (int j=threadIdx.x;j<t.paths*width;j+=product_threads)
        W[j]=k<K ? p[offset+j/width*K+k] : 0;
    __syncthreads();

    const int end=Grad ? t.paths : components;
    for (int q=blockIdx.y/sides*groups+group;q<end;q+=gridDim.y/sides*groups) {
        const int row=q+(Grad ? 3*components : Rev ? (1+side)*components : 0);
        T v=0;
        Real<T> grad=0;
        auto contract=[&](int h) {
            auto term=t.terms[h];
            unsigned code=term.code;
            T left=fields[(code&255)*lanes+lane],right=fields[size+((code>>8)&255)*lanes+lane];
            int c=code>>16;
            if constexpr (Grad) grad+=((left*right)*fields[2*size+c*lanes+lane]).d*term.value;
            else v+=left*right*(W[c*width+lane%width]*term.value);
        };
        int h=t.row[row],last=t.row[row+1];
        for (;h+8<=last;h+=8) {
            #pragma unroll
            for (int j=0;j<8;++j) contract(h+j);
        }
        for (;h<last;++h) contract(h);
        if constexpr (Grad) {
            // Sum all magnetic orders and the panel's atoms before adding
            // to the caller's accumulated parameter VJP.
            unsigned mask=lanes==32 ? 0xffffffffu : 0xffffu<<(threadIdx.x&16);
            for (int d=lanes/2;d>=width;d/=2) grad+=__shfl_down_sync(mask,grad,d,lanes);
            if (lane<width && k<K) atomicAdd(p.grad+offset+q*K+k,grad);
        } else if (active) {
            size_t j=base+q*K;
            if constexpr (!Rev) y[j]=v;
            else if (!side) da[j]+=v;
            else db[j]=add_b ? db[j]+v : v;
        }
    }
}

// Mix has already seeded dq and du. V=U*B and U=Q*A first write db
// and da respectively; only Q=A*B accumulates both input pullbacks.
template<bool Rev,class T> void local_product(cudaStream_t st,int n,int K,Params<T> p,ProductRows<Real<T>> t,int offset,
        const T* a,const T* b,T* y,T* da,T* db,const T* dy,bool add_b=false) {
    constexpr int atoms=product_lanes<T>/product_ranks;
    constexpr int groups=product_threads/product_lanes<T>;
    constexpr int blocks=(components+groups-1)/groups;
    dim3 grid((n+atoms-1)/atoms,Rev ? blocks*2 : blocks,(K+product_ranks-1)/product_ranks);
    int bytes=sizeof(Real<T>)*t.paths*product_ranks;
    couple<Rev,false><<<grid,product_threads,bytes,st>>>(n,K,p,t,offset,a,b,y,da,db,dy,add_b);
    if constexpr (Rev && mixed_v<T>) {
        grid.y=blocks;
        couple<true,true><<<grid,product_threads,0,st>>>(n,K,p,t,offset,a,b,y,da,db,dy,add_b);
    }
}
} // namespace f3r::detail
