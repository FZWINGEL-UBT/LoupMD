#pragma once
// Low-rank atom-local refinement, motivated by Chen et al., DTM,
// https://arxiv.org/abs/2611.40243. In contrast to the V10 diagonal
// products, three learned mixtures choose distinct radial inputs. The
// first four densities are never overwritten, so reverse needs no tape.
// One lane per rank, only two output channels per irrep; no new edges.
template<class T>
__device__ __forceinline__ T pooled_sum(T value, unsigned mask, int width) {
    for (int h=width/2;h;h>>=1) {
        if constexpr (std::is_same_v<T,typename ScalarOf<T>::type>)
            value+=__shfl_xor_sync(mask,value,h,width);
        else {
            value.v+=__shfl_xor_sync(mask,value.v,h,width);
            value.d+=__shfl_xor_sync(mask,value.d,h,width);
        }
    }
    return value;
}

template<bool Back, int Rank, class T, class R>
__global__ void k_pooled(int n, const int* species, const R* weights, T* G, T* H, R* gradient) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/Rank;
    if (i>=n) return;
    using L=EdgeS1D;
    const int lane=threadIdx.x%Rank;
    const unsigned mask=((1u<<Rank)-1)<<((threadIdx.x&31)-lane);
    const int base=16*(Rank*species[i]+lane);
    const R* w=weights+base;
    T* v=G+size_t(i)*L::M1+L::OFF1;
    T* q=G+size_t(i)*L::M1+L::OFF2;
    T x[3]{}, y[3]{}, Q[5]{}, a[3], b[5];
    #pragma unroll
    for (int k=0;k<4;++k) {
        #pragma unroll
        for (int j=0;j<3;++j) {
            x[j]+=w[k]*v[3*k+j];
            y[j]+=w[4+k]*v[3*k+j];
        }
        #pragma unroll
        for (int j=0;j<5;++j) Q[j]+=w[8+k]*q[5*k+j];
    }
    T norm(R(1));
    #pragma unroll
    for (int j=0;j<3;++j) norm+=x[j]*x[j]+y[j]*y[j];
    #pragma unroll
    for (int j=0;j<5;++j) norm+=Q[j]*Q[j];
    const T inv=num_rsqrt(norm);
    q_apply(Q,x,a);
    q_project(x,y,b);
    if constexpr (!Back) {
        #pragma unroll
        for (int k=0;k<2;++k) {
            #pragma unroll
            for (int j=0;j<3;++j) {
                T sum=pooled_sum(w[12+k]*inv*a[j],mask,Rank);
                if (lane==j) v[3*(4+k)+j]+=sum;
            }
            #pragma unroll
            for (int j=0;j<5;++j) {
                T sum=pooled_sum(w[14+k]*inv*b[j],mask,Rank);
                if (lane==j%Rank) q[5*(4+k)+j]+=sum;
            }
        }
    } else {
        T* dv=H+size_t(i)*L::M1+L::OFF1;
        T* dq=H+size_t(i)*L::M1+L::OFF2;
        T da[3]{}, db[5]{}, radius(R(0));
        #pragma unroll
        for (int k=0;k<2;++k) {
            T av(R(0)), bq(R(0));
            #pragma unroll
            for (int j=0;j<3;++j) {
                T u=dv[3*(4+k)+j]*inv;
                av+=a[j]*u;
                da[j]+=w[12+k]*u;
            }
            #pragma unroll
            for (int j=0;j<5;++j) {
                T h=dq[5*(4+k)+j]*inv;
                bq+=b[j]*h;
                db[j]+=w[14+k]*h;
            }
            if (gradient) {
                atomic_add_pgrad(gradient+base+12+k,av);
                atomic_add_pgrad(gradient+base+14+k,bq);
            }
            radius+=w[12+k]*av+w[14+k]*bq;
        }
        radius*=inv*inv;
        T dx[3], by[3], dy[3], dQ[5];
        q_apply(Q,da,dx);
        q_apply(db,y,by);
        q_apply(db,x,dy);
        q_project(da,x,dQ);
        #pragma unroll
        for (int j=0;j<3;++j) {
            dx[j]+=by[j]-radius*x[j];
            dy[j]-=radius*y[j];
        }
        #pragma unroll
        for (int j=0;j<5;++j) dQ[j]-=radius*Q[j];
        #pragma unroll
        for (int k=0;k<4;++k) {
            T wx(R(0)),wy(R(0)),wq(R(0));
            #pragma unroll
            for (int j=0;j<3;++j) {
                wx+=v[3*k+j]*dx[j];
                wy+=v[3*k+j]*dy[j];
                T sum=pooled_sum(w[k]*dx[j]+w[4+k]*dy[j],mask,Rank);
                if (lane==j) dv[3*k+j]+=sum;
            }
            #pragma unroll
            for (int j=0;j<5;++j) {
                wq+=q[5*k+j]*dQ[j];
                T sum=pooled_sum(w[8+k]*dQ[j],mask,Rank);
                if (lane==j%Rank) dq[5*k+j]+=sum;
            }
            if (gradient) {
                atomic_add_pgrad(gradient+base+k,wx);
                atomic_add_pgrad(gradient+base+4+k,wy);
                atomic_add_pgrad(gradient+base+8+k,wq);
            }
        }
    }
}

template<bool Back, class T, class R>
inline void pooled(const LoupFConfig& c, int n, const int* species, const R* p, T* G,
                   T* H=nullptr, R* grad=nullptr, cudaStream_t stream=nullptr) {
    if (!c.tensor_rank || !n) return;
    const int off=c.pooled_offset(0);
    auto launch=[&](auto r) {
        constexpr int rank=decltype(r)::value;
        k_pooled<Back,rank><<<(n+(128/rank)-1)/(128/rank),128,0,stream>>>(
            n,species,p+off,G,H,grad ? grad+off : nullptr);
    };
    if (c.tensor_rank==4) launch(std::integral_constant<int,4>{});
    else launch(std::integral_constant<int,8>{});
}
