#pragma once
#include "local.cuh"
namespace f3r::detail {
// One feature per (CG path, output magnetic component), not per CG term
// or edge. Each bank's forward contraction writes the unweighted response;
// mixed reverse needs only its dot with the output cotangent for dtheta.
struct FeatureRange { int begin,end,path; };
struct FeatureTerm { int pair; float coeff; };
struct PathStage {
    const int* row;
    const FeatureRange* ranges;
    const FeatureTerm* terms;
    const int* by_path;
    const int2* inputs;
    int count,paths,banks;
    Dual<float>* values;
};
// These counts follow from summing 2L+1 over all allowed ordered paths.
constexpr int send_count=1050,joint_count=1500;
template<class Storage> struct PathTape {
    Storage rows,ranges,terms,by_path,inputs,values;
    PathStage layout{};
    void build(const Couplings& t,int width,int count,int banks,size_t blocks) {
        std::vector<int> row{0},ptr{0};
        std::vector<FeatureRange> group;
        std::vector<FeatureTerm> route;
        std::vector<std::vector<int2>> transpose(t.paths);
        std::vector<int2> index;
        route.reserve(t.terms.size());
        for (auto v:t.terms) route.push_back({v.a*width+v.b,float(v.value)});
        for (int q=0;q<components;++q) {
            for (int c=t.row[q];c<t.row[q+1];) {
                int begin=c,path=t.terms[c].path;
                while (c<t.row[q+1] && t.terms[c].path==path) ++c;
                transpose[path].push_back({q,int(group.size())});
                group.push_back({begin,c,path});
            }
            row.push_back(int(group.size()));
        }
        require(int(group.size())==count,"unexpected CG response shape");
        for (auto& items:transpose) {
            index.insert(index.end(),items.begin(),items.end());
            ptr.push_back(int(index.size()));
        }
        values.allocate(3*blocks*banks*count*sizeof(Dual<float>));
        layout={rows.upload(row),ranges.upload(group),terms.upload(route),by_path.upload(ptr),
                inputs.upload(index),count,t.paths,banks,static_cast<Dual<float>*>(values.ptr)};
    }
    PathStage stage(int b,size_t blocks) const {
        if (!blocks) return {};
        PathStage t=layout;
        t.values+=b*blocks*t.banks*t.count;
        return t;
    }
};
// Each lane writes adjacent features. All readers finish before the shared
// moment is reused for the final reduction over paths with a common output.
template<int Count,int Threads> __device__ Dual<float> cache_paths(PathStage t,int bank,size_t block,
        int K,int offset,Params<Dual<float>> p,Dual<float>* matrix) {
    constexpr int per_lane=(Count+Threads-1)/Threads;
    int h=threadIdx.x,k=block%K;
    auto* out=t.values+(block*t.banks+bank)*Count;
    Dual<float> partial[per_lane]={};
    #pragma unroll
    for(int j=0;j<per_lane;++j) {
        int f=h+j*Threads;
        if(f<Count) {
            auto r=t.ranges[f];
            Dual<float> v=0;
            for(int c=r.begin;c<r.end;++c) {
                auto term=t.terms[c];
                v+=matrix[term.pair]*term.coeff;
            }
            out[f]=v;
            partial[j]=v*p[offset+r.path*K+k];
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<per_lane;++j) matrix[h+j*Threads]=partial[j];
    __syncthreads();
    int q=h/4;
    Dual<float> sum=0;
    if(q<components) for(int f=t.row[q]+h%4;f<t.row[q+1];f+=4) sum+=matrix[f];
    return sum;
}
__global__ void cached_gradient(int K,Params<Dual<float>> p,int offset,int dynamic,
        PathStage t,const Dual<float>* dq) {
    int h=threadIdx.x;
    size_t block=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    int i=block/K,k=block%K;
    __shared__ float buffer[2*components];
    auto bar=reinterpret_cast<Dual<float>*>(buffer);
    if (h<components) bar[h]=dq[(size_t(i)*components+h)*K+k];
    __syncthreads();
    for(int bank=0;bank<t.banks;++bank) {
        auto base=t.values+(block*t.banks+bank)*t.count;
        for(int path=h;path<t.paths;path+=blockDim.x) {
            float sum=0;
            for(int j=t.by_path[path];j<t.by_path[path+1];++j) {
                auto item=t.inputs[j];
                sum+=(base[item.y]*bar[item.x]).d;
            }
            p.add((bank ? dynamic : offset)+path*K+k,Dual<float>(0,sum));
        }
    }
}
} // namespace f3r::detail
