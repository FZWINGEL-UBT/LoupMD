#pragma once
// Reuse production list construction directly, without linking the engine's
// model dispatch, library ABI, or any of its MACE/LR/JIT dependencies.
#include "neighbors.cu"
#include <cub/device/device_scan.cuh>
#include "force.cuh"

namespace md {
struct Neighbors {
    loup::CellMat64 cell{};
    int n, bins[3], reach[3], B, fill_threads, nscan, builds = 0;
    double radius, volume, skin;
    float rlo, rhi;
    Device<double> ref, wrapped, bin_pos;
    Device<float4> pos_f;
    Device<int> wrap, bin, counts, offsets, cursor, atom, bin_wrap, bin_sp, degrees, row, shifts, rebuild;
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
        counts.reserve(B+1); offsets.reserve(B+1); cursor.reserve(B);
        atom.reserve(n); bin_pos.reserve(3*n); pos_f.reserve(n); bin_wrap.reserve(3*n); bin_sp.reserve(n);
        degrees.reserve(n+1); row.reserve(n+1); rebuild.reserve(1);
        size_t a=0,b=0;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,a,counts.p,offsets.p,B+1));
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,b,degrees.p,row.p,n+1));
        scan.reserve(std::max(a,b));
    }
    size_t shared_bytes() const { return (fill_threads/loup::kNeighborLanes)*sizeof(int)*nscan; }
    void build(cudaStream_t st, const double* pos, Potential& model) {
        int nx=bins[0],ny=bins[1],nz=bins[2],rx=reach[0],ry=reach[1],rz=reach[2];
        int blocks=(n+127)/128, threads=n*loup::kNeighborLanes;
        counts.zero(B+1,st); degrees.zero(n+1,st);
        loup::wrap_and_bin_kernel<<<blocks,128,0,st>>>(n,cell,nx,ny,nz,pos,wrapped.p,wrap.p,bin.p,counts.p);
        size_t bytes=scan.capacity;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,bytes,counts.p,offsets.p,B+1,st));
        CUDA_CHECK_THROW(cudaMemcpyAsync(cursor.p,offsets.p,B*sizeof(int),cudaMemcpyDeviceToDevice,st));
        loup::scatter_bins_kernel<<<blocks,128,0,st>>>(n,wrapped.p,wrap.p,model.active.p,bin.p,cursor.p,
                                                        atom.p,bin_pos.p,pos_f.p,bin_wrap.p,bin_sp.p);
        loup::count_neighbors_kernel<<<(threads+127)/128,128,0,st>>>(n,cell,nx,ny,nz,rx,ry,rz,radius*radius,rlo,rhi,
            wrapped.p,bin.p,offsets.p,atom.p,bin_pos.p,pos_f.p,degrees.p);
        bytes=scan.capacity;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,bytes,degrees.p,row.p,n+1,st));
        int edges;
        CUDA_CHECK_THROW(cudaMemcpyAsync(&edges,row.p+n,sizeof(int),cudaMemcpyDeviceToHost,st));
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        require(edges>=0 && edges<=INT_MAX/3,"invalid edge count");
        if (size_t(edges)>col.capacity) {
            size_t cap=size_t(edges)+edges/4;
            col.reserve(cap); keys.reserve(cap); shifts.reserve(3*cap); model.vec.reserve(cap);
        }
        loup::fill_neighbors_kernel<<<(threads+fill_threads-1)/fill_threads,fill_threads,shared_bytes(),st>>>(
            n,model.S,cell,nx,ny,nz,rx,ry,rz,radius*radius,rlo,rhi,wrapped.p,wrap.p,model.active.p,bin.p,
            offsets.p,atom.p,bin_pos.p,pos_f.p,bin_wrap.p,bin_sp.p,row.p,reinterpret_cast<int*>(col.p),shifts.p,keys.p,nullptr);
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
