#pragma once
#include "geometry.cuh"
namespace f3r::detail {
// One matrix view per contiguous input segment (no materialized concat).
// Components of an irrep share weights but have disjoint activation rows.
template<class T> struct DenseView {
    const T *x,*bar;
    T* dx;
    int sx,sy,rows,cols,base,pull_end,grad_end;
};
template<class T,int Count> struct DenseBatch {
    DenseView<T> view[Count];
    int size=0,pulls=0,grads=0;
    void add(const T* x,T* dx,const T* bar,int sx,int sy,int rows,int cols,int base,int count) {
        int tiles=count*((rows+31)/32);
        pulls+=tiles;
        if constexpr (mixed_v<T>) grads+=tiles*((cols+31)/32);
        view[size++]={x,bar,dx,sx,sy,rows,cols,base,pulls,grads};
    }
    template<bool Grad> __device__ DenseView<T> tile(int& h,int& c) const {
        int j=0,t=blockIdx.y;
        auto end=[&](int i) { return Grad ? view[i].grad_end : view[i].pull_end; };
        while (t>=end(j)) ++j;
        auto v=view[j];
        if (j) t-=end(j-1);
        if constexpr (Grad) {
            int cols=(v.cols+31)/32;
            c=32*(t%cols); t/=cols;
        }
        int rows=(v.rows+31)/32;
        h=32*(t%rows);
        int m=t/rows;
        v.bar+=m*v.cols;
        if constexpr (Grad) v.x+=m*v.rows;
        else v.dx+=m*v.rows;
        return v;
    }
};
// 32x32 transpose tile. One warp consumes four rows of adjoints with
// contiguous weight reads and preserves the original dot-product order.
template<bool Add,class T,int Count> __global__ void dense_pull(Params<T> p,int n,
        const __grid_constant__ DenseBatch<T,Count> batch) {
    __shared__ Real<T> weight[32][33];
    int row,col;
    auto v=batch.template tile<false>(row,col);
    int lane=threadIdx.x%32,warp=threadIdx.x/32,h=row+lane;
    int first=16*blockIdx.x+warp;
    T sum[4]={};
    for (int k=0;k<v.cols;k+=32) {
        #pragma unroll
        for (int j=0;j<32;j+=4)
            if (row+j+warp<v.rows && k+lane<v.cols)
                weight[j+warp][lane]=p[v.base+(row+j+warp)*v.cols+k+lane];
        __syncthreads();
        #pragma unroll 8
        for (int j=0;j<min(32,v.cols-k);++j) {
            Real<T> w=h<v.rows ? weight[lane][j] : 0;
            #pragma unroll
            for (int r=0;r<4;++r) if (first+4*r<n) sum[r]+=v.bar[size_t(first+4*r)*v.sy+k+j]*w;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r=0;r<4;++r) if (first+4*r<n && h<v.rows) {
        T& dest=v.dx[size_t(first+4*r)*v.sx+h];
        if constexpr (Add) dest+=sum[r]; else dest=sum[r];
    }
}
// Only the tangent of X^T * bar reaches the mixed VJP. Register-block a
// 4x4 outer product and reduce the atom dimension before touching grad.
template<class T,int Count> __global__ void dense_grad(Params<T> p,int n,
        const __grid_constant__ DenseBatch<T,Count> batch) {
    int row,col;
    auto v=batch.template tile<true>(row,col);
    int h=row+threadIdx.x/8,c=col+threadIdx.x%8;
    Real<T> sum[4][4]={};
    int first=blockIdx.x*64;
    for (int i=first;i<min(n,first+64);++i) {
        T x[4],bar[4];
        #pragma unroll
        for (int a=0;a<4;++a) {
            if (h+8*a<v.rows) x[a]=v.x[size_t(i)*v.sx+h+8*a];
            if (c+8*a<v.cols) bar[a]=v.bar[size_t(i)*v.sy+c+8*a];
        }
        #pragma unroll
        for (int a=0;a<4;++a)
            #pragma unroll
            for (int b=0;b<4;++b) sum[a][b]+=(x[a]*bar[b]).d;
    }
    #pragma unroll
    for (int a=0;a<4;++a) if (h+8*a<v.rows)
        #pragma unroll
        for (int b=0;b<4;++b) if (c+8*b<v.cols)
            atomicAdd(p.grad+v.base+(h+8*a)*v.cols+c+8*b,sum[a][b]);
}
template<bool Pull,bool Add=true,class T,int Count> void dense_reverse(cudaStream_t st,int n,Params<T> p,
        const DenseBatch<T,Count>& batch) {
    if constexpr (Pull)
        dense_pull<Add><<<dim3((n+15)/16,batch.pulls),128,0,st>>>(p,n,batch);
    if constexpr (mixed_v<T>)
        dense_grad<<<dim3((n+63)/64,batch.grads),64,0,st>>>(p,n,batch);
}
} // namespace f3r::detail
