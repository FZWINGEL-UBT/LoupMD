// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "loup_f3r/engine.cuh"
#include "model.hpp"
#include "neighbors.cu"
#include "cell.cu"
#include "../loup_f_gate1/common/extxyz_dataset.hpp"
#include <climits>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <numeric>

namespace md {
using namespace loup_f_g1;

inline void require(bool ok,const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class T> struct Device {
    T* p=nullptr;
    size_t capacity=0;
    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device() { if (p) cudaFree(p); }
    void reserve(size_t n) {
        if (n<=capacity) return;
        if (p) CUDA_CHECK_THROW(cudaFree(p));
        p=nullptr;
        CUDA_CHECK_THROW(loup::device_malloc(&p,n*sizeof(T)));
        capacity=n;
    }
    void upload(const T* src,size_t n) {
        reserve(n);
        if (n) CUDA_CHECK_THROW(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& src) { upload(src.data(),src.size()); }
    void get(T* dst,size_t n) const { CUDA_CHECK_THROW(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost)); }
    T value() const { T v; get(&v,1); return v; }
    void clear(size_t n,cudaStream_t st) {
        reserve(n);
        CUDA_CHECK_THROW(cudaMemsetAsync(p,0,n*sizeof(T),st));
    }
};

// Like tools/loup_f_md, keep bin membership stable with a radix sort on
// (bin, input index); an atomic scatter would reorder FP32 sums on rebuild.
__global__ void gather_bins(int n,const int* ids,const double* x,const int* wrap,const int* sp,
                            float4* xf,double* bx,int* bw,int* bs) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    int i=ids[j];
    xf[j]=make_float4(x[3*i],x[3*i+1],x[3*i+2],0);
    if (!bx) return;
    bs[j]=sp[i];
    for (int k=0;k<3;++k) {
        bx[3*j+k]=x[3*i+k];
        bw[3*j+k]=wrap[3*i+k];
    }
}

// fill_neighbors_kernel stores w_j - w_i - image for x_i - x_j. F3R
// uses x_j - x_i + image. Never infer the image by minimum-image rounding:
// repeated images (including nonzero images of i itself) are distinct edges.
__global__ void cart_images(const int* edges,const int* shifts,const loup::CellDev* cell,double* image) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e>=*edges) return;
    const double* h=cell->h;
    for (int k=0;k<3;++k)
        image[3*e+k]=-(shifts[3*e]*h[k]+shifts[3*e+1]*h[3+k]+shifts[3*e+2]*h[6+k]);
}

struct Neighbors {
    Device<double> ref,wrapped,bin_pos,image;
    Device<float4> pos_f;
    Device<int> index,wrap,bin,counts,offsets,atom,bin_wrap,bin_sp,degrees,row,col,shifts,rebuild;
    Device<uint32_t> keys;
    Device<char> scan;
    Device<loup::CellDev> cell;
    int n=0,edges=0,builds=0;
    double cutoff,skin,initial_volume=0;

    Neighbors(double rc,double s):cutoff(rc),skin(s) {}
    void resize_edges(int count) {
        require(count>=0 && count<=INT_MAX/3,"invalid neighbor count");
        edges=count;
        if (size_t(edges)<=col.capacity && col.p) return;
        size_t cap=std::clamp(edges+edges/4,1,INT_MAX/3);
        col.reserve(cap); keys.reserve(cap); shifts.reserve(3*cap); image.reserve(3*cap);
    }
    void images(cudaStream_t st) const {
        cart_images<<<(col.capacity+127)/128,128,0,st>>>(row.p+n,shifts.p,cell.p,image.p);
    }
    void build(cudaStream_t st,const double* pos,const int* sp,int species,const double* lattice,bool moving_cell=false) {
        const double radius=cutoff+skin;
        loup::CellMat64 mat;
        double heights[3],volume;
        loup::compute_cell_mat(lattice,mat,volume,heights);
        int bins[3],reach[3],nb=1,stencil=1;
        for (int k=0;k<3;++k) {
            require(std::isfinite(heights[k]) && heights[k]>0,"invalid cell height");
            bins[k]=int(std::clamp(std::floor(heights[k]/radius),1.,64.));
            nb*=bins[k];
            double span=std::ceil(radius*bins[k]/heights[k]);
            require(span>0 && span<=128,"cell too thin for neighbor stencil");
            reach[k]=int(span);
            stencil*=2*reach[k]+1;
        }
        constexpr int lanes=loup::kNeighborLanes;
        int fill=128;
        auto shared=[&]{ return (fill/lanes)*sizeof(int)*stencil; };
        while (fill>32 && shared()>48*1024) fill/=2;
        require(shared()<=48*1024,"neighbor stencil exceeds shared memory");
        require(n<INT_MAX/lanes,"too many atoms");
        const int blocks=(n+127)/128,threads=n*lanes;
        const int nx=bins[0],ny=bins[1],nz=bins[2],rx=reach[0],ry=reach[1],rz=reach[2];
        double band=.01;
        for (double v:mat.c) band=std::max(band,1e-5*std::abs(v));
        double lo=std::max(0.,radius-band),hi=radius+band;
        const float rlo=lo*lo,rhi=hi*hi;
        loup::CellDev dev{};
        std::copy_n(mat.c,9,dev.h); std::copy_n(mat.inv,9,dev.ref_inv);
        dev.volume=volume; dev.v0=initial_volume; dev.r_list=radius; dev.r_max=cutoff;
        cell.upload(&dev,1);
        if (size_t(n)>index.capacity) {
            std::vector<int> ids(n); std::iota(ids.begin(),ids.end(),0); index.upload(ids);
        }
        ref.reserve(3*n); wrapped.reserve(3*n); wrap.reserve(3*n); bin.reserve(n); pos_f.reserve(n);
        offsets.reserve(nb+1); row.reserve(n+1); counts.clear(nb+1,st); degrees.clear(n+1,st);
        size_t a=0,b=0,c=0;
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,a,counts.p,offsets.p,nb+1,st));
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(nullptr,b,degrees.p,row.p,n+1,st));
        int bits=0;
        if (nb>1) {
            while ((1<<bits)<nb) ++bits;
            atom.reserve(n); bin_pos.reserve(3*n); bin_wrap.reserve(3*n); bin_sp.reserve(n);
            CUDA_CHECK_THROW(cub::DeviceRadixSort::SortPairs(nullptr,c,bin.p,bin_sp.p,index.p,atom.p,n,0,bits,st));
        }
        scan.reserve(std::max({a,b,c}));
        loup::wrap_and_bin_kernel<<<blocks,128,0,st>>>(n,mat,nx,ny,nz,pos,wrapped.p,wrap.p,bin.p,counts.p);
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,a,counts.p,offsets.p,nb+1,st));
        if (nb>1)
            CUDA_CHECK_THROW(cub::DeviceRadixSort::SortPairs(scan.p,c,bin.p,bin_sp.p,index.p,atom.p,n,0,bits,st));
        const int* ids=nb>1 ? atom.p : index.p;
        const double* xyz=nb>1 ? bin_pos.p : wrapped.p;
        gather_bins<<<blocks,128,0,st>>>(n,ids,wrapped.p,wrap.p,sp,pos_f.p,nb>1?bin_pos.p:nullptr,bin_wrap.p,bin_sp.p);
        loup::count_neighbors_kernel<<<(threads+127)/128,128,0,st>>>(n,mat,nx,ny,nz,rx,ry,rz,radius*radius,rlo,rhi,
            wrapped.p,bin.p,offsets.p,ids,xyz,pos_f.p,degrees.p);
        CUDA_CHECK_THROW(cub::DeviceScan::ExclusiveSum(scan.p,b,degrees.p,row.p,n+1,st));
        int count;
        CUDA_CHECK_THROW(cudaMemcpyAsync(&count,row.p+n,sizeof(int),cudaMemcpyDeviceToHost,st));
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        resize_edges(count);
        loup::fill_neighbors_kernel<<<(threads+fill-1)/fill,fill,shared(),st>>>(n,species,mat,nx,ny,nz,rx,ry,rz,
            radius*radius,rlo,rhi,wrapped.p,wrap.p,sp,bin.p,offsets.p,ids,xyz,pos_f.p,nb>1?bin_wrap.p:wrap.p,
            nb>1?bin_sp.p:sp,row.p,col.p,shifts.p,keys.p,nullptr);
        CUDA_CHECK_THROW(cudaMemcpyAsync(ref.p,pos,3*n*sizeof(double),cudaMemcpyDeviceToDevice,st));
        rebuild.clear(2,st); // rebuild verdict + previous sample's failure, fetched together
        if (!moving_cell) images(st);
        ++builds;
    }

    // Independent image enumeration for --mode check, and for single-point
    // isolated / partial-PBC inputs. Never used for a moving trajectory.
    void reference(const Frame& f) {
        EdgeList csr;
        build_frame_csr(f,cutoff,csr);
        require(csr.col.size()<=INT_MAX/3,"too many edges");
        resize_edges(int(csr.col.size()));
        row.upload(csr.row); col.upload(csr.col);
        std::vector<double> shift(3*edges);
        for (int i=0;i<n;++i) for (int e=csr.row[i];e<csr.row[i+1];++e) {
            int j=csr.col[e];
            const double d[]={csr.dx[e],csr.dy[e],csr.dz[e]};
            for (int k=0;k<3;++k) shift[3*e+k]=d[k]-(f.pos[3*j+k]-f.pos[3*i+k]);
        }
        image.upload(shift);
    }
};
} // namespace md
