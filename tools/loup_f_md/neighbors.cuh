#pragma once
// Reuse production list construction directly, without linking the engine's
// model dispatch, library ABI, or any of its MACE/LR/JIT dependencies.
#include "neighbors.cu"
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include "force.cuh"

namespace md {
// An atomic bin cursor makes the FP32 moment summation order depend on
// warp scheduling, even at step zero. Gather in stable (bin, atom) order.
__global__ void gather_bins(int n,const int* atom,const double* x,const int* wrap,const int* species,
                            float4* xf,double* bx,int* bw,int* bs) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    const int i=atom[j];
    xf[j]=make_float4(x[3*i],x[3*i+1],x[3*i+2],0);
    if (!bx) return; // A single bin is already in input order.
    bs[j]=species[i];
    for (int k=0;k<3;++k) {
        bx[3*j+k]=x[3*i+k];
        bw[3*j+k]=wrap[3*i+k];
    }
}

struct Neighbors {
    loup::CellMat64 cell{};
    int n, bins[3], reach[3], B, fill_threads, nscan, builds = 0, bin_bits = 0;
    double radius, volume, skin;
    float rlo, rhi;
    Device<double> ref, wrapped, bin_pos;
    Device<float4> pos_f;
    Device<int> wrap, bin, counts, offsets, atom, bin_wrap, bin_sp, degrees, row, shifts, rebuild;
    Device<uint32_t> col, keys;
    Device<char> scan;

    Neighbors(const Frame& f, double rc, double s) : n(f.n), radius(rc+s), skin(s) {
        double heights[3];
        loup::compute_cell_mat(f.cell,cell,volume,heights);
        B=1; nscan=1;
        for (int k=0;k<3;++k) {
            require(f.pbc[k] && std::isfinite(heights[k]) && heights[k]>0, "MD requires a fully periodic cell");
            bins[k]=int(std::clamp(std::floor(heights[k]/radius),1.,64.));
            B*=bins[k];
            double span=std::ceil(radius*bins[k]/heights[k]);
            require(span>0 && span<=128,"cell too thin for neighbor stencil");
            reach[k]=int(span);
            nscan*=2*reach[k]+1;
        }
        fill_threads=128;
        while (fill_threads>32 && shared_bytes()>48*1024) fill_threads/=2;
        require(shared_bytes()<=48*1024,"neighbor stencil exceeds shared memory");
        double band=0.01;
        for (double x:f.cell) band=std::max(band,1e-5*std::abs(x));
        double lo=std::max(0.,radius-band), hi=radius+band;
        rlo=float(lo*lo); rhi=float(hi*hi);
        wrapped.reserve(n*3); ref.reserve(n*3); wrap.reserve(n*3); bin.reserve(n);
        counts.reserve(B+1); offsets.reserve(B+1); pos_f.reserve(n);
        degrees.reserve(n+1); row.reserve(n+1); rebuild.reserve(1);
        size_t a=0,b=0,sort=0;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,a,counts.p,offsets.p,B+1));
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,b,degrees.p,row.p,n+1));
        if (B>1) {
            while ((1<<bin_bits)<B) ++bin_bits;
            atom.reserve(n); bin_pos.reserve(3*n); bin_wrap.reserve(3*n); bin_sp.reserve(n);
            CUDA_CHECK_THROW(cub::DeviceRadixSort::SortPairs(nullptr,sort,bin.p,bin_sp.p,
                degrees.p,atom.p,n,0,bin_bits));
        }
        scan.reserve(std::max({a,b,sort}));
    }
    size_t shared_bytes() const { return (fill_threads/loup::kNeighborLanes)*sizeof(int)*nscan; }
    void build(cudaStream_t st, const double* pos, Potential& model) {
        int nx=bins[0],ny=bins[1],nz=bins[2],rx=reach[0],ry=reach[1],rz=reach[2];
        int blocks=(n+127)/128, threads=n*loup::kNeighborLanes;
        counts.zero(B+1,st); degrees.zero(n+1,st);
        loup::wrap_and_bin_kernel<<<blocks,128,0,st>>>(n,cell,nx,ny,nz,pos,wrapped.p,wrap.p,bin.p,counts.p);
        size_t bytes=scan.capacity;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,bytes,counts.p,offsets.p,B+1,st));
        if (B>1) {
            bytes=scan.capacity;
            // Reuse the identity frame indices and discard sorted keys
            // when gather_bins writes the species in their place.
            CUDA_CHECK_THROW(cub::DeviceRadixSort::SortPairs(scan.p,bytes,bin.p,bin_sp.p,
                model.index.p,atom.p,n,0,bin_bits,st));
        }
        int* ids=B>1 ? atom.p : model.index.p;
        double* xyz=B>1 ? bin_pos.p : wrapped.p;
        gather_bins<<<blocks,128,0,st>>>(n,ids,wrapped.p,wrap.p,model.active.p,pos_f.p,
                                         bin_pos.p,bin_wrap.p,bin_sp.p);
        loup::count_neighbors_kernel<<<(threads+127)/128,128,0,st>>>(n,cell,nx,ny,nz,rx,ry,rz,radius*radius,rlo,rhi,
            wrapped.p,bin.p,offsets.p,ids,xyz,pos_f.p,degrees.p);
        bytes=scan.capacity;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,bytes,degrees.p,row.p,n+1,st));
        int edges;
        CUDA_CHECK_THROW(cudaMemcpyAsync(&edges,row.p+n,sizeof(int),cudaMemcpyDeviceToHost,st));
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        require(edges>=0 && edges<=INT_MAX/3,"invalid edge count");
        if (size_t(edges)>col.capacity) {
            size_t cap=size_t(edges)+edges/4;
            col.reserve(cap); keys.reserve(cap); shifts.reserve(3*cap);
            if (!model.c.facto_s && !model.c.f4) model.vec.reserve(cap);
        }
        loup::fill_neighbors_kernel<<<(threads+fill_threads-1)/fill_threads,fill_threads,shared_bytes(),st>>>(
            n,model.S,cell,nx,ny,nz,rx,ry,rz,radius*radius,rlo,rhi,wrapped.p,wrap.p,model.active.p,bin.p,
            offsets.p,ids,xyz,pos_f.p,B>1 ? bin_wrap.p : wrap.p,B>1 ? bin_sp.p : model.active.p,
            row.p,reinterpret_cast<int*>(col.p),shifts.p,keys.p,nullptr);
        if (model.c.facto_s || model.c.f4) {
            require(!(edges&1),"standalone model requires both directed edges");
            int cap=std::max(2,int(col.capacity+(col.capacity&1)));
            if (model.c.f4) model.cavity.rebuild(n,cap,row.p,reinterpret_cast<int*>(col.p),shifts.p,st);
            else model.facto.rebuild(n,cap,edges,row.p,reinterpret_cast<int*>(col.p),shifts.p,st);
        }
        CUDA_CHECK_THROW(cudaMemcpyAsync(ref.p,pos,n*3*sizeof(double),cudaMemcpyDeviceToDevice,st));
        rebuild.zero(1,st);
        ++builds;
    }
    bool expired(cudaStream_t st) {
        int flag;
        CUDA_CHECK_THROW(cudaMemcpyAsync(&flag,rebuild.p,sizeof(flag),cudaMemcpyDeviceToHost,st));
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        return flag!=0;
    }
};
} // namespace md
