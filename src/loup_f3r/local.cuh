#pragma once
#include "density.cuh"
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
                    if (left) {
                        d+=z.da[out+k]*p[left+h];
                        p.add(left+h,x[in+c]*z.da[out+k]);
                    }
                    d+=z.db[out+k]*p[right+h];
                    p.add(right+h,x[in+c]*z.db[out+k]);
                }
                dx[in+c]+=d;
            }
        }
    }
}
// MACE (Batatia et al., arXiv:2206.07697, sec. 3): higher-order products.
// F3R keeps independent left/right projections, ordered path weights and
// both parities at each of Q=A*B, U=Q*A and V=U*B.
template<bool Rev,class T> __global__ void couple(Shape s,Params<T> p,Routes t,int offset,
        const T* a,const T* b,T* y,T* da,T* db,const T* dy) {
    int i=blockIdx.x;
    size_t base=size_t(i)*components*s.K;
    for (int j=blockIdx.y*blockDim.x+threadIdx.x;j<components*s.K;j+=blockDim.x*gridDim.y) {
        int q=j/s.K,k=j%s.K;
        T v=0;
        for (int h=t.row[q];h<t.row[q+1];++h) {
            Term path=t.terms[h];
            size_t ia=base+path.a*s.K+k,ib=base+path.b*s.K+k;
            int w=offset+path.path*s.K+k;
            Real<T> c=Real<T>(path.value);
            if constexpr (!Rev) v+=a[ia]*b[ib]*(p[w]*c);
            else {
                T bar=dy[base+j]*c;
                atomic_add_num(da+ia,bar*p[w]*b[ib]);
                atomic_add_num(db+ib,bar*p[w]*a[ia]);
                p.add(w,bar*a[ia]*b[ib]);
            }
        }
        if constexpr (!Rev) y[base+j]=v;
    }
}
// Fused concat and matrix multiplication. No materialized concatenations.
template<bool Rev,class T> __global__ void mix(Shape s,Params<T> p,Local L,const T* x,
        const T* anchor,T* dx,T* danchor,Scratch<T> z) {
    int i=blockIdx.x;
    for (int q=blockIdx.y;q<components;q+=gridDim.y) {
        int l=irrep(q),w=s.w[l],n=l<5 ? 2*w : w;
        size_t in=size_t(i)*s.W+s.offset(l,q-start(l)),a=(size_t(i)*components+q)*s.K;
        int base=L.mix[l];
        if constexpr (!Rev) {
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
        } else {
            for (int h=threadIdx.x;h<n+3*s.K;h+=blockDim.x) {
                T d=0;
                int k=h-n;
                T v=h<w ? x[in+h] : h<n ? anchor[in+h-w] : k<s.K ? z.q[a+k] :
                    k<2*s.K ? z.u[a+k-s.K] : z.v[a+k-2*s.K];
                for (int c=0;c<w;++c) {
                    T bar=z.dy[in+c];
                    d+=bar*p[base+h*w+c];
                    p.add(base+h*w+c,bar*v);
                }
                if (h<w) dx[in+h]+=d;
                else if (h<n) danchor[in+h-w]+=d;
                else if (k<s.K) z.dq[a+k]=d;
                else if (k<2*s.K) z.du[a+k-s.K]=d;
                else z.dv[a+k-2*s.K]=d;
            }
        }
    }
}
// Scalar gates see the complete dynamic chemical subspace. The denominator
// is strictly positive even for directionally degenerate environments.
template<bool Rev,class T> __global__ void refine(Shape s,Params<T> p,Local L,const T* x,T* out,
        T* dx,const T* dout,Scratch<T> z) {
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
        if constexpr (Rev) {
            T bar=dot*inv*g*(T(1)-g);
            for (int j=0;j<s.w[0];++j) {
                int wgt=L.gate+j*s.H+h;
                atomic_add_num(dx+a+j,bar*p[wgt]);
                p.add(wgt,bar*x[a+j]);
            }
        }
    }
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
