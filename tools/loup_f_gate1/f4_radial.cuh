#pragma once
#include "f4_base.cuh"
#include "facto_elements.hpp"

namespace loup_f::f4 {

// Loup-F4 ordered chemistry. Fixed R31 chemical priors (including the
// Cordero radii, doi:10.1039/B801115J) supplement, not replace, learned
// identity. The atom MLP reads the same learned embedding without R31.
template<class R>
inline bool radial_prior(int z,R* out) {
    double x[31];
    if(!facto::reconstructed_element(z,x))return false;
    for(int k=0;k<31;++k)out[k]=R(x[k]);
    return true;
}

// Outer C3 envelope of Liu et al., arXiv:2611.03276 Eq. 2. Keep the
// fourth-order root explicit near the cutoff. The bridge and local passes
// apply their own envelopes, independent of the shared spline domain.
template<class N>
__host__ __device__ __forceinline__ N cutoff(N r,typename ScalarOf<N>::type rc,N& slope) {
    using R=typename ScalarOf<N>::type;
    if(num_val(r)>=rc){slope=N(0);return N(0);}
    const R inv=R(1)/rc;
    const N x=r*inv,u=(rc-r)*inv,x2=x*x,u2=u*u;
    slope=(R(-504)*inv)*x2*x2*x*u2*u;
    return u2*u2*(R(1)+x*(R(4)+x*(R(10)+x*(R(20)+x*(R(35)+R(56)*x)))));
}

namespace radial_detail {
// Coefficients [center,neighbor,24,channels] followed by two small
// species tables: t[S,48] and P[S,32] = [t left | t right]. They are
// independent of geometry, image shift and method, and constant over MD.
template<class R>
__global__ void project(Layout l,const R* p,const R* prior,R* t,R* proj) {
    const int z=blockIdx.x,c=threadIdx.x;
    __shared__ R h[48];
    if(c<48) {
        R v=p[l.emb+48*z+c];
        #pragma unroll
        for(int k=0;k<31;++k)v+=prior[31*z+k]*p[l.priorW+48*k+c];
        h[c]=v;
        t[48*z+c]=v;
    }
    __syncthreads();
    if(c<32) {
        const R* w=p+(c<16 ? l.left : l.right)+(c%16);
        R v=0;
        #pragma unroll
        for(int k=0;k<48;++k)v+=h[k]*w[16*k];
        proj[32*z+c]=v;
    }
}

// C_ij = base + (1/sqrt(16)) sum_q L_iq R_jq mode_q. Reuse each
// mode load across eight pairs and each pair factor across 128 columns.
template<class R>
__global__ void compile_table(int s,int width,const R* base,const R* mode,const R* proj,R* coeff) {
    const int p0=8*blockIdx.y,c=128*blockIdx.x+threadIdx.x;
    const int p=p0+threadIdx.x/16,q=threadIdx.x%16;
    __shared__ R factor[8][16];
    factor[threadIdx.x/16][q]=p<s*s ? R(.25)*proj[32*(p/s)+q]*proj[32*(p%s)+16+q] : R(0);
    __syncthreads();
    if(c>=width)return;
    R out[8];
    #pragma unroll
    for(int j=0;j<8;++j)out[j]=base[c];
    #pragma unroll
    for(int k=0;k<16;++k) {
        const R w=mode[k*width+c];
        #pragma unroll
        for(int j=0;j<8;++j)out[j]+=factor[j][k]*w;
    }
    #pragma unroll
    for(int j=0;j<8;++j)if(p0+j<s*s)coeff[(p0+j)*width+c]=out[j];
}
} // namespace radial_detail

// Cardinal quintic B-spline (de Boor, A Practical Guide to Splines): 24
// controls, 19 uniform spans on [0,6] A. Only six adjacent controls are
// live. Evaluate the left three pieces and reflect for the right three.
// This object is register-local and can be reused across channels. The
// consumer selects live edges and applies any nonlinearities and cutoffs.
template<class N,class R>
struct Spline {
    const R* coeff;
    R* dcoeff;
    int stride;
    N w[6],dw[6];

    __device__ __forceinline__ Spline(const Plan& plan,const Batch<N,R>& b,int i,int j,N r) {
        constexpr R rate=R(19./6.);
        const N t=r*rate;
        const int first=num_val(t)<R(19) ? int(num_val(t)) : 18;
        stride=plan.channels();
        const int off=((b.sp[i]*plan.s+b.sp[j])*24+first)*stride;
        coeff=b.coeff+off;
        if constexpr(!std::is_same_v<N,R>)dcoeff=b.dcoeff+off;
        const N u=t-R(first);
        #pragma unroll
        for(int side=0;side<2;++side) {
            // All three pieces are evaluated at x, x+1, x+2 measured
            // from the same support boundary. At u=0 the stencil is
            // [1,26,66,26,1,0]/120, identical to the previous span at u=1.
            const N x=side ? u : R(1)-u;
            const N x2=x*x,x4=x2*x2;
            const R a=R(1./120.),d=(side ? rate : -rate)*R(1./24.);
            const int k=side ? 5 : 0,step=side ? -1 : 1;
            w[k]=a*x4*x;
            w[k+step]=a*(R(1)+x*(R(5)+x*(R(10)+x*(R(10)+x*(R(5)-R(5)*x)))));
            w[k+2*step]=a*(R(26)+x*(R(50)+x*(R(20)+x*(R(-20)+x*(R(-20)+R(10)*x)))));
            dw[k]=d*x4;
            dw[k+step]=d*(R(1)+x*(R(4)+x*(R(6)+x*(R(4)-R(5)*x))));
            dw[k+2*step]=d*(R(10)+x*(R(8)+x*(R(-12)+x*(R(-16)+R(10)*x))));
        }
    }
    __device__ __forceinline__ N eval(int c) const {
        N v(0);
        #pragma unroll
        for(int k=0;k<6;++k)v+=coeff[k*stride+c]*w[k];
        return v;
    }
    __device__ __forceinline__ N back(int c,N bar) const {
        N slope(0);
        #pragma unroll
        for(int k=0;k<6;++k) {
            int at=k*stride+c;
            slope+=coeff[at]*dw[k];
            // Coefficients depend on parameters only. Once the Dual seed
            // has been contracted, their compiler VJP is entirely real.
            if constexpr(!std::is_same_v<N,R>)atomic_add_pgrad(dcoeff+at,bar*w[k]);
        }
        return bar*slope;
    }
};

template<class N,class R>
__device__ __forceinline__ N radial(const Plan& plan,const Batch<N,R>& b,int i,int j,N r,int k) {
    return Spline<N,R>(plan,b,i,j,r).eval(k);
}
template<class N,class R>
__device__ __forceinline__ N radial_back(const Plan& plan,const Batch<N,R>& b,int i,int j,N r,int k,N bar) {
    return Spline<N,R>(plan,b,i,j,r).back(k,bar);
}

namespace radial_detail {
// Compile adjoints with fixed reduction order and one writer per output.
// Each warp sees consecutive channels. Zero dC tiles (absent species or
// untouched spline spans) have no work beyond loading the upstream seed.
template<class R>
__global__ void mode_grad(int s,int width,const R* dc,const R* proj,R* db,R* dm) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,c=32*blockIdx.x+lane;
    R sums[17]={};
    for(int p=warp;p<s*s;p+=8) {
        R bar=dc[p*width+c];
        if(bar==R(0))continue;
        sums[16]+=bar;
        #pragma unroll
        for(int q=0;q<16;++q)
            sums[q]+=bar*(R(.25)*proj[32*(p/s)+q]*proj[32*(p%s)+16+q]);
    }
    __shared__ R tile[17][8][32];
    #pragma unroll
    for(int q=0;q<17;++q)tile[q][warp][lane]=sums[q];
    __syncthreads();
    for(int q=warp;q<17;q+=8) {
        R value=0;
        #pragma unroll
        for(int j=0;j<8;++j)value+=tile[q][j][lane];
        if(q==16)db[c]+=value;else dm[q*width+c]+=value;
    }
}

// Differentiate the two roles independently, including i==j. A CTA owns
// four ranks for one species; never materialize an S*S*rank adjoint.
template<class R>
__global__ void project_grad(int s,int width,const R* dc,const R* mode,const R* proj,R* dp) {
    const int i=blockIdx.x,q0=4*blockIdx.y,lane=threadIdx.x%32,warp=threadIdx.x/32;
    R out[8]={};
    for(int j=warp;j<s;j+=4) {
        R dot[8]={};
        for(int k=lane;k<width;k+=32) {
            const R a=dc[(i*s+j)*width+k],b=dc[(j*s+i)*width+k];
            if(a==R(0) && b==R(0))continue;
            #pragma unroll
            for(int q=0;q<4;++q) {
                const R w=mode[(q0+q)*width+k];
                dot[q]+=a*w;dot[q+4]+=b*w;
            }
        }
        #pragma unroll
        for(int q=0;q<4;++q) {
            out[q]+=dot[q]*proj[j*32+16+q0+q];
            out[q+4]+=dot[q+4]*proj[j*32+q0+q];
        }
    }
    __shared__ R tile[8][4];
    #pragma unroll
    for(int k=0;k<8;++k) {
        R x=out[k];
        #pragma unroll
        for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
        if(!lane)tile[k][warp]=x;
    }
    __syncthreads();
    const int k=threadIdx.x;
    if(k<8)dp[i*32+q0+(k%4)+16*(k/4)]=R(.25)*((tile[k][0]+tile[k][1])+(tile[k][2]+tile[k][3]));
}

template<class R>
__global__ void embedding_grad(int s,Layout l,const R* p,R* gp,const R* dp,R* dt) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=s*48)return;
    const int z=k/48,c=k%48;
    R out=0;
    #pragma unroll
    for(int q=0;q<16;++q) {
        out+=dp[32*z+q]*p[l.left+16*c+q];
        out+=dp[32*z+16+q]*p[l.right+16*c+q];
    }
    dt[k]=out;
    gp[l.emb+k]+=out; // the atom MLP also contributes to this parameter
}

template<class R>
__global__ void map_grad(int s,Layout l,const R* prior,const R* t,const R* dp,const R* dt,R* gp) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<48*32) {
        const int c=k/32,q=k%32;
        R v=0;
        for(int z=0;z<s;++z)v+=t[z*48+c]*dp[z*32+q];
        gp[(q<16 ? l.left : l.right)+16*c+q%16]+=v;
    } else {
        k-=48*32;
        if(k>=31*48)return;
        R v=0;
        for(int z=0;z<s;++z)v+=prior[z*31+k/48]*dt[z*48+k%48];
        gp[l.priorW+k]+=v;
    }
}
} // namespace radial_detail

// Compile once per parameter change. The caller zeros the coefficient
// adjoints before the mixed reverse; the appended scratch is overwritten.
template<bool Back,class N,class R>
inline void compile_radial(const Plan& plan,const Layout& l,const Batch<N,R>& b,cudaStream_t st=nullptr) {
    const int s=plan.s,width=24*plan.channels(),size=s*s*width;
    R* t=b.coeff+size;
    R* proj=t+48*s;
    if constexpr(!Back) {
        radial_detail::project<<<s,64,0,st>>>(l,b.p,b.prior,t,proj);
        radial_detail::compile_table<<<dim3((width+127)/128,(s*s+7)/8),128,0,st>>>(
            s,width,b.p+l.base,b.p+l.mode,proj,b.coeff);
    } else {
        R* dt=b.dcoeff+size;
        R* dp=dt+48*s;
        // All V49 channel counts (8,32,36) make 24*F a multiple of 32.
        radial_detail::mode_grad<<<width/32,256,0,st>>>(s,width,b.dcoeff,proj,b.gp+l.base,b.gp+l.mode);
        radial_detail::project_grad<<<dim3(s,4),128,0,st>>>(s,width,b.dcoeff,b.p+l.mode,proj,dp);
        radial_detail::embedding_grad<<<(s*48+127)/128,128,0,st>>>(s,l,b.p,b.gp,dp,dt);
        radial_detail::map_grad<<<(48*32+31*48+127)/128,128,0,st>>>(s,l,b.prior,t,dp,dt,b.gp);
    }
}
} // namespace loup_f::f4
