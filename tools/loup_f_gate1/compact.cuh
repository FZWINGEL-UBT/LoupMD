#pragma once
// V39: compact tensor products (SPACE, arXiv:2610.10830, II.5), here
// used in alternating additive couplings. X = sI/sqrt(3)+[v]x/sqrt(2)+Q.
// This is an isometry for the Frobenius product. Under inversion the
// polar vector negates, i.e. X -> X^T. Squaring commutes with transpose;
// a product of two arbitrary matrices would not preserve that parity.

template<class T>
__device__ __forceinline__ void compact_pack(const T* z,T* a) {
    using R=typename ScalarOf<T>::type;
    constexpr R b=R(loup_f::INV_SQRT2_D), c=R(loup_f::INV_SQRT6_D);
    const T s=R(0.57735026918962576451)*z[0];
    a[0]=s+b*z[4]-c*z[5]; a[4]=s-b*z[4]-c*z[5]; a[8]=s+(R(2)*c)*z[5];
    a[1]=b*(z[6]-z[3]); a[3]=b*(z[6]+z[3]);
    a[2]=b*(z[7]+z[2]); a[6]=b*(z[7]-z[2]);
    a[5]=b*(z[8]-z[1]); a[7]=b*(z[8]+z[1]);
}

template<class T>
__device__ __forceinline__ void compact_unpack(const T* a,T* z) {
    using R=typename ScalarOf<T>::type;
    constexpr R b=R(loup_f::INV_SQRT2_D), c=R(loup_f::INV_SQRT6_D);
    z[0]=R(0.57735026918962576451)*(a[0]+a[4]+a[8]);
    z[1]=b*(a[7]-a[5]); z[2]=b*(a[2]-a[6]); z[3]=b*(a[3]-a[1]);
    z[4]=b*(a[0]-a[4]); z[5]=c*(R(2)*a[8]-a[0]-a[4]);
    z[6]=b*(a[1]+a[3]); z[7]=b*(a[2]+a[6]); z[8]=b*(a[5]+a[7]);
}

// Y = X²/sqrt(1+X:X) has at most linear growth. Its pullback uses
// X^T H + H X^T and the derivative of the common normalization.
template<bool Back,class T>
__device__ __forceinline__ void compact_product(const T* x,T inv,const T* h,T* y) {
    #pragma unroll
    for (int i=0;i<3;++i) {
        #pragma unroll
        for (int j=0;j<3;++j) {
            T t(0);
            #pragma unroll
            for (int k=0;k<3;++k) {
                if constexpr (Back) t+=x[k*3+i]*h[k*3+j]+h[i*3+k]*x[j*3+k];
                else t+=x[i*3+k]*x[k*3+j];
            }
            y[i*3+j]=t*inv;
        }
    }
}

// Three input and three output copies of each irrep, in the S1-D layout.
__device__ constexpr int compact_slot(int copy,int m) {
    return m==0 ? copy : m<4 ? EdgeS1D::OFF1+3*copy+m-1 : EdgeS1D::OFF2+5*copy+m-4;
}
__device__ constexpr int compact_group(int m) { return m==0 ? 0 : m<4 ? 1 : 2; }

template<bool Back,class T,class R>
__global__ void k_compact(int n,int depth,const int* species,const R* weights,T* G,T* H,R* grad) {
    constexpr int rank=LoupFConfig::matrix_rank;
    const int atom=(blockIdx.x*blockDim.x+threadIdx.x)/rank;
    if (atom>=n) return;
    const int lane=threadIdx.x%rank;
    const unsigned mask=((1u<<rank)-1)<<((threadIdx.x&31)-lane);
    const size_t start=size_t(atom)*EdgeS1D::M1;
    // One subwarp per atom; no edge work or additional global tape.
    for (int iter=0;iter<depth;++iter) {
        const int layer=Back ? depth-1-iter : iter;
        const int src=3*layer, dst=3-src;
        const int off=18*(rank*(depth*species[atom]+layer)+lane);
        const R* w=weights+off;
        T z[9]{},x[9],y[9];
        #pragma unroll
        for (int k=0;k<3;++k) {
            #pragma unroll
            for (int m=0;m<9;++m)
                z[m]+=w[3*k+compact_group(m)]*G[start+compact_slot(src+k,m)];
        }
        T sq(1);
        #pragma unroll
        for (int m=0;m<9;++m) sq+=z[m]*z[m];
        const T inv=num_rsqrt(sq);
        compact_pack(z,x);
        compact_product<false,T>(x,inv,nullptr,y);
        compact_unpack(y,z);
        T dz[9]{};
        #pragma unroll
        for (int k=0;k<3;++k) {
            T dw[3]{};
            #pragma unroll
            for (int m=0;m<9;++m) {
                const int g=compact_group(m), j=9+3*k+g;
                const size_t idx=start+compact_slot(dst+k,m);
                // Only the second shear overwrites inputs needed by the
                // first pullback. Undo it before changing subwarp roles.
                if (!Back || layer) {
                    const T delta=subwarp_sum(w[j]*z[m],mask,rank);
                    if (lane==m%rank) {
                        if constexpr (Back) G[idx]-=delta;
                        else G[idx]+=delta;
                    }
                }
                if constexpr (Back) {
                    const T u=H[idx];
                    dz[m]+=w[j]*u;
                    if (grad) dw[g]+=u*z[m];
                }
            }
            if constexpr (Back) if (grad) {
                #pragma unroll
                for (int g=0;g<3;++g) atomic_add_pgrad(grad+off+9+3*k+g,dw[g]);
            }
        }
        if constexpr (Back) {
            T scale(0);
            #pragma unroll
            for (int m=0;m<9;++m) scale+=dz[m]*z[m];
            scale*=inv*inv;
            T h[9];
            compact_pack(dz,h);
            compact_product<true>(x,inv,h,y);
            #pragma unroll
            for (int m=0;m<9;++m) y[m]-=scale*x[m];
            compact_unpack(y,dz);
            #pragma unroll
            for (int k=0;k<3;++k) {
                T dw[3]{};
                #pragma unroll
                for (int m=0;m<9;++m) {
                    const int g=compact_group(m);
                    const size_t idx=start+compact_slot(src+k,m);
                    if (grad) dw[g]+=G[idx]*dz[m];
                    const T delta=subwarp_sum(w[3*k+g]*dz[m],mask,rank);
                    if (lane==m%rank) H[idx]+=delta;
                }
                if (grad) {
                    #pragma unroll
                    for (int g=0;g<3;++g) atomic_add_pgrad(grad+off+3*k+g,dw[g]);
                }
            }
        }
        if (iter+1<depth) __syncwarp(mask);
    }
}

template<bool Back,class T,class R>
inline void compact(const LoupFConfig& c,int n,const int* species,const R* p,T* G,
                    T* H=nullptr,R* grad=nullptr,cudaStream_t stream=nullptr) {
    if (!c.matrix_depth || !n) return;
    const int off=c.matrix_offset(0);
    k_compact<Back><<<(n*c.matrix_rank+127)/128,128,0,stream>>>(
        n,c.matrix_depth,species,p+off,G,H,grad ? grad+off : nullptr);
}
