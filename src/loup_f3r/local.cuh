#pragma once
#include "density.cuh"
#include "dense.cuh"
#include "local_product.cuh"
namespace f3r::detail {
struct Routes { const int* row; const Term* terms; };
template<class T> struct Scratch {
    T *a,*b,*q,*u,*v,*da,*db,*dq,*du,*dv,*y,*dy;
};
// Rank-k operands share the same channel map for all components of an
// irrep, never across parity sectors. Reverse assigns one lane per input.
template<bool Rev,bool Message,class T> __global__ void project(Shape s,Params<T> p,Local L,Edge E,
        const T* x,T* dx,Scratch<T> z) {
    int i=blockIdx.x;
    int fields=Message && s.mode==2 ? 1 : components;
    for (int q=blockIdx.y;q<fields;q+=gridDim.y) {
        int l=irrep(q),w=s.w[l];
        int left=Message ? E.receiver[l] : L.left[l],right=Message ? E.sender[l] : L.right[l];
        size_t in=size_t(i)*s.W+s.offset(l,q-start(l)),out=(size_t(i)*components+q)*s.K;
        if constexpr (!Rev) {
            for (int k=threadIdx.x;k<s.K;k+=blockDim.x) {
                T a=0,b=0;
                for (int c=0;c<w;++c) {
                    T v=x[in+c];
                    if (left) a+=v*p[left+c*s.K+k];
                    b+=v*p[right+c*s.K+k];
                }
                z.a[out+k]=a; z.b[out+k]=b;
            }
        } else {
            for (int c=threadIdx.x;c<w;c+=blockDim.x) {
                T d=0;
                for (int k=0;k<s.K;++k) {
                    int h=c*s.K+k;
                    if (left) d+=z.da[out+k]*p[left+h];
                    d+=z.db[out+k]*p[right+h];
                }
                dx[in+c]+=d;
            }
        }
    }
}
template<bool Message,class T> void project_grad(cudaStream_t st,int n,Shape s,Params<T> p,
        Local L,Edge E,const T* x,Scratch<T> z) {
    DenseBatch<T,20> batch;
    for (int l=0;l<(Message && s.mode==2 ? 1 : 10);++l) {
        int left=Message ? E.receiver[l] : L.left[l],right=Message ? E.sender[l] : L.right[l];
        int m=2*(l%5)+1,q=center(l)-l%5;
        auto add=[&](int w,T* bar) {
            batch.add(x+s.base[l],nullptr,bar+q*s.K,s.W,components*s.K,s.w[l],s.K,w,m);
        };
        if (left) add(left,z.da);
        add(right,z.db);
    }
    dense_reverse<false>(st,n,p,batch);
}
// Fused concat and matrix multiplication. No materialized concatenations.
template<class T> __global__ void mix(Shape s,Params<T> p,Local L,const T* x,
        const T* anchor,Scratch<T> z) {
    int i=blockIdx.x;
    for (int q=blockIdx.y;q<components;q+=gridDim.y) {
        int l=irrep(q),w=s.w[l],n=l<5 ? 2*w : w;
        size_t in=size_t(i)*s.W+s.offset(l,q-start(l)),a=(size_t(i)*components+q)*s.K;
        int base=L.mix[l];
        for (int c=threadIdx.x;c<w;c+=blockDim.x) {
            T v=0;
            for (int h=0;h<w;++h) {
                v+=x[in+h]*p[base+h*w+c];
                if (l<5) v+=anchor[in+h]*p[base+(w+h)*w+c];
            }
            for (int k=0;k<s.K;++k) {
                int b=base+(n+k)*w+c;
                v+=z.q[a+k]*p[b]+z.u[a+k]*p[b+s.K*w]+z.v[a+k]*p[b+2*s.K*w];
            }
            z.y[in+c]=v;
        }
    }
}
template<class T> void mix_reverse(cudaStream_t st,int n,Shape s,Params<T> p,Local L,
        const T* x,const T* anchor,T* dx,T* danchor,Scratch<T> z) {
    DenseBatch<T,15> inputs;
    DenseBatch<T,30> products;
    for (int l=0;l<10;++l) {
        int w=s.w[l],m=2*(l%5)+1,b=s.base[l],q=(center(l)-l%5)*s.K,base=L.mix[l];
        inputs.add(x+b,dx+b,z.dy+b,s.W,s.W,w,w,base,m);
        base+=w*w;
        if (l<5) {
            inputs.add(anchor+b,danchor+b,z.dy+b,s.W,s.W,w,w,base,m);
            base+=w*w;
        }
        auto add=[&](T* y,T* dy) {
            products.add(y+q,dy+q,z.dy+b,components*s.K,s.W,s.K,w,base,m);
            base+=s.K*w;
        };
        add(z.q,z.dq); add(z.u,z.du); add(z.v,z.dv);
    }
    dense_reverse<true>(st,n,p,inputs);
    dense_reverse<true,false>(st,n,p,products);
}
// Scalar gates see the complete dynamic chemical subspace. The denominator
// is strictly positive even for directionally degenerate environments.
template<bool Rev,class T> __global__ void refine(Shape s,Params<T> p,Local L,const T* x,T* out,
        const T* dout,Scratch<T> z) {
    int i=blockIdx.x;
    size_t a=size_t(i)*s.W;
    for (int h=blockIdx.y*blockDim.x+threadIdx.x;h<s.H;h+=gridDim.y*blockDim.x) {
        int l=sector_channel(s,h),w=s.w[l],n=2*(l%5)+1;
        size_t at=a+s.base[l]+h-s.channel[l];
        T norm=1,dot=0,g=0;
        for (int j=0;j<s.w[0];++j) g+=x[a+j]*p[L.gate+j*s.H+h];
        g=num_sigmoid(g);
        for (int m=0;m<n;++m) {
            T v=z.y[at+m*w]; norm+=v*v;
            if constexpr (Rev) dot+=v*dout[at+m*w];
        }
        T inv=num_rsqrt(norm);
        for (int m=0;m<n;++m) {
            size_t j=at+m*w;
            if constexpr (!Rev) out[j]=x[j]+g*inv*z.y[j];
            else z.dy[j]=g*inv*(dout[j]-dot*inv*inv*z.y[j]);
        }
        // The post-refine checkpoint is dead on reverse. Reuse its first
        // n*H entries for the compact, per-channel gate adjoint.
        if constexpr (Rev) out[size_t(i)*s.H+h]=dot*inv*g*(T(1)-g);
    }
}
template<class T> void gate_reverse(cudaStream_t st,int n,Shape s,Params<T> p,Local L,
        const T* x,T* dx,const T* bar) {
    DenseBatch<T,1> batch;
    batch.add(x,dx,bar,s.W,s.H,s.w[0],s.H,L.gate,1);
    dense_reverse<true>(st,n,p,batch);
}
// Contributions from even scalars and smooth 0+ norm contractions only.
template<bool Rev,class T> __global__ void readout(Graph g,Shape s,Params<T> p,Local L,
        const T* x,T* dx,const double* e0,double* energy,Seeds seeds) {
    int i=blockIdx.x,f=frame(g,i),head=method(g,i);
    double sum=0;
    if (!threadIdx.x && e0) sum=e0[head*s.S+g.species[i]];
    for (int h=threadIdx.x;h<s.H;h+=blockDim.x) {
        int l=sector_channel(s,h),w=s.w[l],n=2*(l%5)+1;
        int weight=L.energy+head*s.H+h;
        size_t at=size_t(i)*s.W+s.base[l]+h-s.channel[l];
        T v=x[at],inv=1;
        if (l) {
            T norm=1;
            for (int m=0;m<n;++m) norm+=x[at+m*w]*x[at+m*w];
            inv=num_rsqrt(norm); v=norm*inv-T(1);
        }
        if constexpr (!Rev) sum+=double(num_val(v))*double(p[weight]);
        else {
            T bar=1;
            if constexpr (mixed_v<T>) bar=T(1,seeds.energy ? seeds.energy[f] : 0.);
            p.add(weight,bar*v);
            for (int m=0;m<n;++m) dx[at+m*w]+=bar*p[weight]*(l ? inv*x[at+m*w] : T(1));
        }
    }
    if constexpr (!Rev) {
        for (int k=16;k;k/=2) sum+=__shfl_down_sync(0xffffffff,sum,k);
        if (!(threadIdx.x&31)) atomicAdd(energy+f,sum);
    }
}
} // namespace f3r::detail
