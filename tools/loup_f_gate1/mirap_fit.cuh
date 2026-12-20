#pragma once
// Wu et al., arXiv:2612.16718, S1B–C (S12–S15), Table S2; MIRAP v1.0.0
// model.py (fitting, mole_weights) and mole.py (fixed composition). The two
// linear readouts are selected by DFT head as well as by species. E0 and
// ZBL are external. Included inside loup_f_g1 after the dual primitives.
namespace mirap {
struct FitLayout {
    int emb,gate_emb,gate_w1,gate_b1,gate_w2,gate_b2,w1,b1,w2,b2,w,v,total;
    FitLayout(int S,int H):emb(0),gate_emb(32*S),gate_w1(gate_emb+16*S),
        gate_b1(gate_w1+16*32),gate_w2(gate_b1+32),gate_b2(gate_w2+32*8),
        w1(gate_b2+8),b1(w1+8*151*128),w2(b1+8*128),b2(w2+8*128*128),
        w(b2+8*128),v(w+H*S*128),total(v+H*S*119) {}
};
namespace fitting {
// Append the bias row to each of the two matrices. The one-frame workspace
// holds cbar, gate preactivation, alpha, merged weights and their transpose.
constexpr int rows=152+129, coeff=rows*128, state=56, stride=state+2*coeff;
static_assert(stride==71992);
__device__ __forceinline__ int expert_row(FitLayout l,int j,int k) {
    if(j<151)return l.w1+(151*k+j)*128;
    if(j==151)return l.b1+k*128;
    if(j<280)return l.w2+(128*k+j-152)*128;
    return l.b2+k*128;
}

// One conditioning vector per structure, never per atom or per pack.
// This pass is outside the repeated force graph for a fixed composition.
template<class R> __global__ void gate(int n,FitLayout l,const int* sp,const int* ptr,
                                      const R* p,R* merged) {
    int f=blockIdx.x,t=threadIdx.x;
    int first=ptr?ptr[f]:0,last=ptr?ptr[f+1]:n;
    R* cache=merged+size_t(f)*stride;
    __shared__ R avg[16],hidden[32];
    if(t<16) {
        double sum=0;
        for(int i=first;i<last;++i)sum+=p[l.gate_emb+16*sp[i]+t];
        cache[t]=avg[t]=R(sum/(last-first));
    }
    __syncwarp();
    R x=p[l.gate_b1+t];
    #pragma unroll
    for(int j=0;j<16;++j)x+=avg[j]*p[l.gate_w1+j*32+t];
    cache[16+t]=x;
    hidden[t]=x*num_sigmoid(x);
    __syncwarp();
    if(t<8) {
        R g=p[l.gate_b2+t];
        #pragma unroll
        for(int j=0;j<32;++j)g+=hidden[j]*p[l.gate_w2+j*8+t];
        R peak=g;
        for(int d=4;d;d/=2)peak=max(peak,__shfl_xor_sync(0xff,peak,d));
        R u=exp(g-peak),den=u;
        for(int d=4;d;d/=2)den+=__shfl_xor_sync(0xff,den,d);
        cache[48+t]=u/den;
    }
}

template<class R> __global__ void merge(FitLayout l,const R* p,R* merged) {
    int x=threadIdx.x,y=threadIdx.y,i=16*blockIdx.y,j=16*blockIdx.x;
    R* cache=merged+size_t(blockIdx.z)*stride;
    R* a=cache+state;
    __shared__ R tile[16][17];
    if(i+y<rows) {
        R sum=0;
        #pragma unroll
        for(int k=0;k<8;++k)sum+=cache[48+k]*p[expert_row(l,i+y,k)+j+x];
        a[(i+y)*128+j+x]=tile[y][x]=sum;
    }
    __syncthreads();
    if(i+x<rows)a[coeff+(j+y)*rows+i+x]=tile[x][y];
}

template<class R> inline void prepare(int n,int b,FitLayout l,const int* sp,const int* ptr,
                                     const R* p,R* merged,cudaStream_t st) {
    gate<<<b,32,0,st>>>(n,l,sp,ptr,p,merged);
    merge<<<dim3(8,(rows+15)/16,b),dim3(16,16),0,st>>>(l,p,merged);
}

// Width-128 SIMT, output channel per thread. Reuse each weight across the
// MD atom tile. In a packed pass even adjacent atoms can use different
// networks, so each CTA processes one atom. The same dots propagate the
// dual tangents and their adjoints without a reduced-precision matmul.
template<int M,int N,int Pitch,class T,class R>
__device__ __forceinline__ void dot(const T* in,const R* w,T (&out)[M]) {
    #pragma unroll 8
    for(int j=0;j<N;++j) {
        R a=w[j*Pitch];
        #pragma unroll
        for(int m=0;m<M;++m)out[m]+=in[m*152+j]*a;
    }
}

template<bool Fixed,class T,class R>
__global__ void evaluate(int n,int s,FitLayout l,const int* sp,const int* frame,const int* head,
        const R* p,const R* stats,T* q,R* e,const T* de,R* gp,const R* merged,T* tape) {
    constexpr bool mixed=std::is_same_v<T,Dual<R>>;
    constexpr int M=Fixed?4:1;
    const int first=M*blockIdx.x,t=threadIdx.x;
    const int f=Fixed?0:frame[first];
    const int method=head?head[f]:0;
    const R* w=merged+size_t(f)*stride+state;
    const T seed=de?de[f]:T(1);
    __shared__ R buf[2*M*152*sizeof(T)/sizeof(R)],partial[M][4];
    T* in=reinterpret_cast<T*>(buf);
    T* hidden=in+M*152;
    T h1[M],slope[M],h2[M],back[M]={};
    int type[M];
    #pragma unroll
    for(int m=0;m<M;++m) {
        int i=first+m;
        type[m]=i<n?sp[i]:0;
        T x(0);
        if(i<n) {
            if(t<119)x=(q[size_t(i)*119+t]-stats[t])*stats[119+t];
            else x=p[l.emb+32*type[m]+t-119];
        }
        in[m*152+t]=x;
        if(t<23)in[m*152+128+t]=p[l.emb+32*type[m]+9+t];
        h1[m]=w[151*128+t]; h2[m]=w[280*128+t];
        if constexpr(mixed)if(gp && t<119)tape[size_t(i)*512+t]=x;
    }
    __syncthreads();
    dot<M,151,128>(in,w+t,h1);
    #pragma unroll
    for(int m=0;m<M;++m) {
        T y;
        num_silu_and_der(h1[m],y,slope[m]);
        hidden[m*152+t]=y;
        if constexpr(mixed)if(gp)tape[size_t(first+m)*512+128+t]=y;
    }
    __syncthreads();
    dot<M,128,128>(hidden,w+152*128+t,h2);
    #pragma unroll
    for(int m=0;m<M;++m) {
        int row=method*s+type[m],o=l.w+128*row+t,v=l.v+119*row+t;
        T y,dy;
        num_silu_and_der(h2[m],y,dy);
        T bar=seed*p[o]*dy;
        if constexpr(mixed) {
            if(gp) {
                atomic_add_pgrad(gp+o,seed*y);
                if(t<119)atomic_add_pgrad(gp+v,seed*in[m*152+t]);
                tape[size_t(first+m)*512+384+t]=bar;
            }
        } else {
            R energy=y*p[o];
            if(t<119)energy+=in[m*152+t]*p[v];
            for(int d=16;d;d/=2)energy+=__shfl_down_sync(0xffffffff,energy,d);
            if(!(t&31))partial[m][t/32]=energy;
        }
        in[m*152+t]=bar;
    }
    __syncthreads();
    if constexpr(!mixed)if(t<M && first+t<n) {
        R energy=(partial[t][0]+partial[t][1])+(partial[t][2]+partial[t][3]);
        if constexpr(Fixed)e[first+t]=energy;
        else atomic_add_real(e+f,energy);
    }
    const R* wt=w+coeff;
    dot<M,128,rows>(in,wt+152+t,back);
    #pragma unroll
    for(int m=0;m<M;++m) {
        T bar=back[m]*slope[m];
        hidden[m*152+t]=bar;
        if constexpr(mixed)if(gp)tape[size_t(first+m)*512+256+t]=bar;
    }
    __syncthreads();
    T dx[M]={};
    dot<M,128,rows>(hidden,wt+t,dx);
    #pragma unroll
    for(int m=0;m<M;++m)if(first+m<n && t<119) {
        R v=p[l.v+119*(method*s+type[m])+t];
        q[size_t(first+m)*119+t]=(dx[m]+seed*v)*stats[119+t];
    }
    if constexpr(mixed)if(gp) {
        if(t>=119)atomic_add_pgrad(gp+l.emb+32*type[0]+t-119,dx[0]);
        if(t<23) {
            T more[1]={};
            dot<1,128,rows>(hidden,wt+128+t,more);
            atomic_add_pgrad(gp+l.emb+32*type[0]+9+t,more[0]);
        }
    }
}

// The tape is [standardized q (padded), h1, preactivation bars 1 and 2].
// One CTA reduces a frame's atoms into four rows of the merged matrix
// gradient. Composition has no geometric tangent: only the tangent of
// the weight adjoint enters either the expert or the gate pullback.
constexpr int row_tiles=(rows+3)/4;
template<class R> __global__ void frame_grad(FitLayout l,const int* sp,const int* ptr,
        const R* p,const Dual<R>* tape,R* merged) {
    int t=threadIdx.x,f=blockIdx.y,j=4*blockIdx.x;
    R* a=merged+size_t(f)*stride+state;
    R dw[4]={};
    for(int i=ptr[f];i<ptr[f+1];++i) {
        const Dual<R>* x=tape+size_t(i)*512;
        Dual<R> bar=x[(j<152?256:384)+t];
        #pragma unroll
        for(int r=0;r<4;++r) {
            int u=j+r;
            if(u<119)dw[r]+=(x[u]*bar).d;
            else if(u<151)dw[r]+=p[l.emb+sp[i]*32+u-119]*bar.d;
            else if(u==151 || u==280)dw[r]+=bar.d;
            else if(u<280)dw[r]+=(x[128+u-152]*bar).d;
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r)if(j+r<rows)a[coeff+(j+r)*128+t]=dw[r];

    // softmax annihilates a common logit adjoint. Center before reducing
    // so the identical experts of the initial model give exactly zero.
    R base[4];
    #pragma unroll
    for(int r=0;r<4;++r)if(j+r<rows)base[r]=p[expert_row(l,j+r,0)+t];
    #pragma unroll
    for(int k=1;k<8;++k) {
        R da=0;
        #pragma unroll
        for(int r=0;r<4;++r)if(j+r<rows)
            da+=dw[r]*(p[expert_row(l,j+r,k)+t]-base[r]);
        for(int d=16;d;d/=2)da+=__shfl_down_sync(0xffffffff,da,d);
        // The forward coefficients are dead; use them for warp partials.
        if(!(t&31))a[(j+t/32)*8+k]=da;
    }
}

// One writer per coefficient across the whole pack; accumulate into the
// caller's gradient (including any earlier microbatches) only once.
template<class R> __global__ void expert_grad(int b,FitLayout l,const R* merged,R* gp) {
    int j=blockIdx.x,t=threadIdx.x;
    R sum[8]={};
    for(int f=0;f<b;++f) {
        const R* cache=merged+size_t(f)*stride;
        R dw=cache[state+coeff+j*128+t];
        #pragma unroll
        for(int k=0;k<8;++k)sum[k]+=cache[48+k]*dw;
    }
    #pragma unroll
    for(int k=0;k<8;++k)gp[expert_row(l,j,k)+t]+=sum[k];
}

template<class R> __global__ void gate_grad(FitLayout l,const int* sp,const int* ptr,
        const R* p,const R* merged,R* gp) {
    int f=blockIdx.x,t=threadIdx.x,k=t%8;
    const R* cache=merged+size_t(f)*stride;
    R da=0;
    if(k)for(int j=t/8;j<4*row_tiles;j+=4)da+=cache[state+j*8+k];
    for(int d=8;d<=16;d*=2)da+=__shfl_xor_sync(0xffffffff,da,d);
    R alpha=cache[48+k],mean=alpha*da;
    for(int d=4;d;d/=2)mean+=__shfl_xor_sync(0xffffffff,mean,d);
    R dg=alpha*(da-mean);
    if(t<8)atomic_add_real(gp+l.gate_b2+t,dg);

    R y,dy,bar=0;
    num_silu_and_der(cache[16+t],y,dy);
    #pragma unroll
    for(int j=0;j<8;++j) {
        R g=__shfl_sync(0xffffffff,dg,j);
        int w=l.gate_w2+t*8+j;
        bar+=g*p[w];
        atomic_add_real(gp+w,y*g);
    }
    bar*=dy;
    atomic_add_real(gp+l.gate_b1+t,bar);
    #pragma unroll
    for(int j=0;j<16;++j) {
        int w=l.gate_w1+j*32+t;
        atomic_add_real(gp+w,cache[j]*bar);
        R dc=bar*p[w];
        for(int d=16;d;d/=2)dc+=__shfl_down_sync(0xffffffff,dc,d);
        if(!t) {
            R per_atom=dc/R(ptr[f+1]-ptr[f]);
            for(int i=ptr[f];i<ptr[f+1];++i)
                atomic_add_real(gp+l.gate_emb+16*sp[i]+j,per_atom);
        }
    }
}
} // namespace fitting

// Bind once per immutable pair of (parameters, composition), not per MD step.
template<class R> inline void prepare_fixed(int n,int s,int h,const int* sp,const R* p,
                                            R* merged,cudaStream_t st=nullptr) {
    fitting::prepare(n,1,FitLayout(s,h),sp,nullptr,p,merged,st);
}

// Nonfixed frames are contiguous atom ranges [ptr[f],ptr[f+1]); each
// evaluation rebuilds its own mixture from the current trainable weights.
// q is consumed and replaced with its raw (before S12) adjoint. No scratch
// allocation, host readback or synchronization during graph capture/replay.
template<bool Fixed,class T,class R> inline void fit(int n,int b,int s,int h,const int* sp,
        const int* frame,const int* head,const int* ptr,const R* p,const R* stats,T* q,R* e,
        const T* de,R* gp,R* merged,T* tape,cudaStream_t st=nullptr) {
    static_assert(!Fixed || std::is_same_v<T,R>);
    FitLayout l(s,h);
    if constexpr(!Fixed)fitting::prepare(n,b,l,sp,ptr,p,merged,st);
    fitting::evaluate<Fixed><<<Fixed?(n+3)/4:n,128,0,st>>>(n,s,l,sp,frame,head,p,stats,q,e,
                                                         de,gp,merged,tape);
    if constexpr(std::is_same_v<T,Dual<R>>)if(gp) {
        fitting::frame_grad<<<dim3(fitting::row_tiles,b),128,0,st>>>(l,sp,ptr,p,tape,merged);
        fitting::expert_grad<<<fitting::rows,128,0,st>>>(b,l,merged,gp);
        fitting::gate_grad<<<b,32,0,st>>>(l,sp,ptr,p,merged,gp);
    }
}
} // namespace mirap
