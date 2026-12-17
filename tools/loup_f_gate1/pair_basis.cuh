// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "loup_f_model.cuh"
#include <map>

namespace loup_f_g1 {

// Cross-element parameterization motivation: Taleblou et al.,
// doi:10.1021/acs.jcim.6c01725. Here we couple only the two aligned
// radial gate banks, never random hidden-unit or multiplet coordinates.
// H is separate; keep the lanthanides together rather than assigning
// them transition-metal columns. Z is in [1,89] by the vocab contract.
inline int chemical_family(int z) {
    if (z==1) return 0;
    if (z==2) return 18;
    if (z<=18) {
        int column=(z-3)%8+1;
        return column<=2 ? column : column+10;
    }
    if (z<=54) return (z-19)%18+1;
    if (z<=56) return z-54;
    if (z<=71 || z==89) return 19;
    return z<=86 ? z-68 : z-86;
}

// P averages identical unordered family pairs, separating elemental
// contacts from distinct partners in the same column. The model sees
// G=T U, T=(I+P)/2. T'=T, T^-1=2I-P. Work in U only inside the optimizer;
// physical gradients have already accumulated through the E/F/S loss.
// A persistent latent copy avoids inverse/forward roundoff at every step.
enum class PairOp { Encode, Pullback, Decode };

template<PairOp op, class Real>
__global__ void k_pair_basis(const int* sets, int n, int off1, int off2,
                             Real* p, Real* ema, Real* grad, Real* latent) {
    // One warp handles four adjacent coefficients in a single group.
    int k=4*threadIdx.y+(threadIdx.x&3);
    bool first=k<G1_N_BASIS1;
    int stride=first ? G1_N_BASIS1 : 4;
    int channel=first ? k : k-G1_N_BASIS1;
    int base=(first ? off1 : off2)+channel;
    Real* raw=latent+(first ? 0 : n*G1_N_BASIS1)+channel;
    int len=n*(G1_N_BASIS1+4);
    int begin=sets[blockIdx.x], end=sets[blockIdx.x+1];
    const int start=begin+int(threadIdx.x/4);
    Real a=0,b=0;
    for (int i=start; i<end; i+=8) {
        int j=sets[i]*stride;
        if constexpr (op==PairOp::Pullback) {
            a+=grad[base+j];
            p[base+j]=raw[j];
            ema[base+j]=raw[len+j];
        } else {
            a+=p[base+j];
            b+=ema[base+j];
        }
    }
    for (int mask=16; mask>=4; mask/=2) {
        a+=__shfl_xor_sync(0xffffffffu,a,mask);
        if constexpr (op!=PairOp::Pullback) b+=__shfl_xor_sync(0xffffffffu,b,mask);
    }
    a/=Real(end-begin);
    if constexpr (op!=PairOp::Pullback) b/=Real(end-begin);
    for (int i=start; i<end; i+=8) {
        int j=sets[i]*stride;
        if constexpr (op==PairOp::Pullback) {
            grad[base+j]=(grad[base+j]+a)*Real(.5);
        } else if constexpr (op==PairOp::Encode) {
            raw[j]=2*p[base+j]-a;
            raw[len+j]=2*ema[base+j]-b;
        } else {
            Real u=p[base+j],v=ema[base+j];
            raw[j]=u;
            raw[len+j]=v;
            p[base+j]=(u+a)*Real(.5);
            ema[base+j]=(v+b)*Real(.5);
        }
    }
}

template<class Real> struct PairBasis {
    int groups=0;
    int* sets=nullptr;
    Real* latent=nullptr;
    PairBasis()=default;
    PairBasis(const PairBasis&)=delete;
    PairBasis& operator=(const PairBasis&)=delete;
    ~PairBasis() {
        if (sets) cudaFree(sets);
        if (latent) cudaFree(latent);
    }

    bool prepare(const LoupFConfig& c, bool shuffled) {
        // Fixed permutation of assignments in increasing Z, independent of
        // dataset/species order, training seed and the sample RNG stream.
        std::map<int,int> assignment;
        for (int i=0;i<c.S;++i) assignment[c.sp_z[i]]=chemical_family(c.sp_z[i]);
        if (shuffled) {
            std::vector<int> labels;
            for (const auto& entry:assignment) labels.push_back(entry.second);
            Rng64 rng(20261217);
            shuffle_indices(labels,rng);
            int k=0;
            for (auto& entry:assignment) entry.second=labels[k++];
        }
        std::map<int,std::vector<int>> bins;
        for (int i=0;i<c.S;++i) for (int j=i;j<c.S;++j) {
            int a=assignment.at(c.sp_z[i]),b=assignment.at(c.sp_z[j]);
            int key=2*g1_sym_pair(a,b,20)+(i==j);
            bins[key].push_back(g1_sym_pair(i,j,c.S));
        }
        if (bins.size()==size_t(c.n_pairs)) return false;
        groups=int(bins.size());
        std::vector<int> indices(groups+1);
        indices.reserve(groups+1+c.n_pairs);
        int t=0;
        for (const auto& entry:bins) {
            indices[t++]=int(indices.size());
            indices.insert(indices.end(),entry.second.begin(),entry.second.end());
        }
        indices[groups]=int(indices.size());
        size_t bytes=indices.size()*sizeof(int);
        LFG1_CUDA_CHECK(cudaMalloc(&sets,bytes));
        LFG1_CUDA_CHECK(cudaMemcpy(sets,indices.data(),bytes,cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMalloc(&latent,2*c.n_pairs*(G1_N_BASIS1+4)*sizeof(Real)));
        return true;
    }

    template<PairOp op> void apply(LoupFModel<Real>& model) const {
        const auto& c=model.cfg;
        k_pair_basis<op><<<groups,dim3(32,(G1_N_BASIS1+4)/4)>>>(sets,c.n_pairs,c.off.G_pair1,
                c.off.G_pair2,model.d_P,model.d_ema,model.d_gP,latent);
        LFG1_CUDA_CHECK(cudaGetLastError());
    }
};

} // namespace loup_f_g1
