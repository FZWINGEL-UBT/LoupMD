#pragma once

#include "loup_f_model.cuh"
#include <algorithm>
#include <numeric>

namespace loup_f_g1 {

// Loup_Foundation_Pareto §6: learn overlap offline, not a geometry-dependent
// gate. Cluster directions of d(loss)/dW1 by element for each eight-lane
// block. These include the forces on *other* atoms through the dual tape.
// This is a nonlinear-trunk heuristic, not the linear ridge deletion identity.
inline bool cluster_bank(LoupFConfig& c, const std::vector<float>& g,
                         const std::vector<size_t>& counts) {
    const int dim = c.D_in1*8;
    std::vector<double> x(c.S*dim), centers(2*dim);
    std::vector<int> usable, labels(c.S);
    std::fill_n(c.route, c.S, 0);
    const size_t total = std::accumulate(counts.begin(), counts.end(), size_t(0));
    // Do not open a route on a handful of atoms in a broad chemistry fit.
    const size_t floor = std::min<size_t>(64, total/(4*c.S));
    for (int block=0; block<8; ++block) {
        usable.clear();
        for (int s=0; s<c.S; ++s) {
            if (counts[s]<floor) continue;
            double* v=x.data()+s*dim;
            for (int k=0; k<c.D_in1; ++k)
                std::copy_n(&g[(s*c.D_in1+k)*64+8*block],8,v+8*k);
            const double n=std::sqrt(std::inner_product(v,v+dim,v,0.));
            if (!std::isfinite(n)) return false;
            if (n==0) continue;
            for (int j=0; j<dim; ++j) v[j]/=n;
            usable.push_back(s);
        }
        if (usable.size()<2) continue;
        // Spherical two-means. Seed with the most supported species and
        // its least aligned peer. Break ties in atomic-number order.
        std::sort(usable.begin(),usable.end(),[&](int a,int b) {
            return counts[a]!=counts[b] ? counts[a]>counts[b] : c.sp_z[a]<c.sp_z[b];
        });
        auto dot=[&](int s, const double* u) {
            const double* v=x.data()+s*dim;
            return std::inner_product(v,v+dim,u,0.);
        };
        double* a=centers.data(); double* b=a+dim;
        std::copy_n(x.data()+usable.front()*dim,dim,a);
        int other=usable.front();
        for (int s:usable) if (dot(s,a)<dot(other,a)) other=s;
        if (dot(other,a)>=1.-1e-12) continue;
        std::copy_n(x.data()+other*dim,dim,b);
        std::fill(labels.begin(),labels.end(),-1);
        size_t support[2]{};
        for (int it=0; it<20; ++it) {
            bool changed=false;
            for (int s:usable) {
                int next=dot(s,b)>dot(s,a);
                changed |= labels[s]!=next;
                labels[s]=next;
            }
            if (!changed) break;
            support[0]=support[1]=0;
            std::fill(centers.begin(),centers.end(),0.);
            for (int s:usable) {
                double* u=labels[s] ? b : a;
                support[labels[s]]+=counts[s];
                for (int j=0; j<dim; ++j) u[j]+=x[s*dim+j];
            }
            if (!support[0] || !support[1]) break;
            for (double* u:{a,b}) {
                const double n=std::sqrt(std::inner_product(u,u+dim,u,0.));
                if (n>0) for (int j=0; j<dim; ++j) u[j]/=n;
            }
        }
        // Copy zero always represents the better-supported group. Rare,
        // unseen and flat-gradient elements retain this common fallback.
        const int common = support[1]>support[0];
        for (int s:usable) if (labels[s]!=common) c.route[s]|=uint8_t(1u<<block);
    }
    return true;
}

inline bool calibrate_bank(LoupFModel<float>& model, const std::vector<Frame>& frames,
                           DevBatch<float>& batch, int batch_size, float wE, float wF, float wS) {
    auto& c=model.cfg;
    std::vector<size_t> counts(c.S);
    std::vector<float> g(size_t(c.S)*c.D_in1*64);
    float* by_species=nullptr;
    LFG1_CUDA_CHECK(cudaMalloc(&by_species,g.size()*sizeof(float)));
    LFG1_CUDA_CHECK(cudaMemsetAsync(by_species,0,g.size()*sizeof(float)));
    std::vector<const Frame*> chunk;
    chunk.reserve(batch_size);
    for (size_t start=0; start<frames.size(); start+=batch_size) {
        chunk.clear();
        for (size_t i=start; i<std::min(frames.size(),start+batch_size); ++i) {
            chunk.push_back(&frames[i]);
            for (int s:frames[i].sp) ++counts[s];
        }
        batch.upload(chunk,model.vocab);
        model.forward_backward_loss_async(batch,wE,wF,wS);
        model.with_site_tape<Dual<float>>([&](auto* t) {
            k_g1_bank_dW1<true><<<dim3((c.D_in1+1)/2,(batch.N+15)/16),128>>>(
                c,batch.N,batch.atom_sp,t,by_species);
        });
    }
    LFG1_CUDA_CHECK(cudaMemcpy(g.data(),by_species,g.size()*sizeof(float),cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaFree(by_species));
    return cluster_bank(c,g,counts);
}

// Weak penalty (lambda/2) ||A-B||² per training frame, applied once before
// SOAP. Neither this term nor the routing pilot belongs to the physical PES.
template<class Real>
__global__ void k_bank_tie(int n, int frames, const Real* w, Real* grad) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<n) {
        const Real pull=Real(1e-4)*Real(frames)*(w[i]-w[i+n]);
        grad[i]+=pull;
        grad[i+n]-=pull;
    }
}

} // namespace loup_f_g1
