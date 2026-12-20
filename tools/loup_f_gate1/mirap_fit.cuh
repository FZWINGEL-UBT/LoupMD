#pragma once
// Wu et al., arXiv:2612.16718, S1B–C (S12–S15), Table S2; MIRAP v1.0.0
// model.py (fitting, mole_weights) and mole.py (fixed composition). The two
// linear readouts are selected by DFT head as well as by species. E0 and
// ZBL are external. Included inside loup_f_g1 after the dual primitives.
namespace mirap {
namespace fitting {
// S and M differ only in these dimensions. In the merged matrices each
// layer's bias occupies the row immediately after its last input.
constexpr int state=56;
template<bool Medium> struct Shape {
    static constexpr int desc=Medium?393:119, width=Medium?256:128;
    static constexpr int input=desc+32, second=input+1, rows=second+width+1;
    static constexpr int coeff=rows*width, stride=state+2*coeff;
    static constexpr int padded=(desc+31)/32*32, tape=padded+3*width;
    static constexpr int warps=width/32, first_tiles=(second+3)/4;
    static constexpr int tiles=first_tiles+(width+1+3)/4;
};
template<bool M> constexpr int merged_size=Shape<M>::stride;
template<bool M> constexpr int tape_size=Shape<M>::tape;
constexpr int stride=merged_size<false>;
static_assert(stride==71992 && tape_size<false> ==512);
static_assert(merged_size<true> ==349752 && tape_size<true> ==1184);
} // namespace fitting

struct FitLayout {
    int emb,gate_emb,gate_w1,gate_b1,gate_w2,gate_b2,w1,b1,w2,b2,w,v,total;
    FitLayout(int S,int H,bool M=false):emb(0),gate_emb(32*S),gate_w1(gate_emb+16*S),
        gate_b1(gate_w1+16*32),gate_w2(gate_b1+32),gate_b2(gate_w2+32*8),w1(gate_b2+8) {
        const int d=M?fitting::Shape<true>::desc:fitting::Shape<false>::desc;
        const int width=M?fitting::Shape<true>::width:fitting::Shape<false>::width;
        b1=w1+8*(d+32)*width; w2=b1+8*width;
        b2=w2+8*width*width; w=b2+8*width;
        v=w+H*S*width; total=v+H*S*d;
    }
};
namespace fitting {
// SOAP stores W1/W2 as [expert][width/128][input row][128]. Biases and
// readouts stay contiguous. Only the merge and its pullback see the slabs.
template<class F> __device__ __forceinline__ int expert_at(FitLayout l,int j,int k,int col) {
    constexpr int H=F::width;
    int slab=k*(H/128)+col/128;
    if(j<F::input)return l.w1+(slab*F::input+j)*128+col%128;
    if(j==F::input)return l.b1+k*H+col;
    if(j<F::rows-1)return l.w2+(slab*H+j-F::second)*128+col%128;
    return l.b2+k*H+col;
}

// One conditioning vector per structure, never per atom or per pack.
// This pass is outside the repeated force graph for a fixed composition.
template<class F,class R> __global__ void gate(int n,FitLayout l,const int* sp,const int* ptr,
                                              const R* p,R* merged) {
    int f=blockIdx.x,t=threadIdx.x;
    int first=ptr?ptr[f]:0,last=ptr?ptr[f+1]:n;
    R* cache=merged+size_t(f)*F::stride;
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

template<class F,class R> __global__ void merge(FitLayout l,const R* p,R* merged) {
    int x=threadIdx.x,y=threadIdx.y,i=16*blockIdx.y,j=16*blockIdx.x;
    R* cache=merged+size_t(blockIdx.z)*F::stride;
    R* a=cache+state;
    __shared__ R tile[16][17];
    if(i+y<F::rows) {
        R sum=0;
        #pragma unroll
        for(int k=0;k<8;++k)sum+=cache[48+k]*p[expert_at<F>(l,i+y,k,j+x)];
        a[(i+y)*F::width+j+x]=tile[y][x]=sum;
    }
    __syncthreads();
    if(i+x<F::rows)a[F::coeff+(j+y)*F::rows+i+x]=tile[x][y];
}

template<class F,class R> inline void prepare(int n,int b,FitLayout l,const int* sp,const int* ptr,
                                             const R* p,R* merged,cudaStream_t st) {
    gate<F><<<b,32,0,st>>>(n,l,sp,ptr,p,merged);
    merge<F><<<dim3(F::width/16,(F::rows+15)/16,b),dim3(16,16),0,st>>>(l,p,merged);
}

// SIMT, one output channel per thread. Reuse each weight across the
// MD atom tile. In a packed pass even adjacent atoms can use different
// networks, so each CTA processes one atom. The same dots propagate the
// dual tangents and their adjoints without a reduced-precision matmul.
template<int M,int N,int Pitch,int Step,class T,class R>
__device__ __forceinline__ void dot(const T* in,const R* w,T (&out)[M]) {
    #pragma unroll 8
    for(int j=0;j<N;++j) {
        R a=w[j*Pitch];
        #pragma unroll
        for(int m=0;m<M;++m)out[m]+=in[m*Step+j]*a;
    }
}

template<bool Fixed,class F,class T,class R>
__global__ void evaluate(int n,int s,FitLayout l,const int* sp,const int* frame,const int* head,
        const R* p,const R* stats,T* q,R* e,const T* de,R* gp,const R* merged,T* tape) {
    constexpr bool mixed=std::is_same_v<T,Dual<R>>;
    constexpr int M=Fixed?4:1,D=F::desc,H=F::width,P=F::second;
    const int first=M*blockIdx.x,t=threadIdx.x;
    const int f=Fixed?0:frame[first];
    const int method=head?head[f]:0;
    const R* w=merged+size_t(f)*F::stride+state;
    const T seed=de?de[f]:T(1);
    __shared__ R buf[M*(P+H)*sizeof(T)/sizeof(R)],partial[M][F::warps];
    T* in=reinterpret_cast<T*>(buf);
    T* hidden=in+M*P;
    T h1[M],slope[M],h2[M],back[M]={};
    int type[M];
    #pragma unroll
    for(int m=0;m<M;++m) {
        int i=first+m;
        type[m]=i<n?sp[i]:0;
        #pragma unroll
        for(int j=t;j<F::input;j+=H) {
            T x(0);
            if(i<n) {
                if(j<D)x=(q[size_t(i)*D+j]-stats[j])*stats[D+j];
                else x=p[l.emb+32*type[m]+j-D];
            }
            in[m*P+j]=x;
            if constexpr(mixed)if(gp && j<D)tape[size_t(i)*F::tape+j]=x;
        }
        h1[m]=w[F::input*H+t]; h2[m]=w[(F::rows-1)*H+t];
    }
    __syncthreads();
    dot<M,F::input,H,P>(in,w+t,h1);
    #pragma unroll
    for(int m=0;m<M;++m) {
        T y;
        num_silu_and_der(h1[m],y,slope[m]);
        hidden[m*H+t]=y;
        if constexpr(mixed)if(gp)tape[size_t(first+m)*F::tape+F::padded+t]=y;
    }
    __syncthreads();
    dot<M,H,H,H>(hidden,w+P*H+t,h2);
    #pragma unroll
    for(int m=0;m<M;++m) {
        int row=method*s+type[m],o=l.w+H*row+t,v=l.v+D*row;
        T y,dy;
        num_silu_and_der(h2[m],y,dy);
        T bar=seed*p[o]*dy;
        if constexpr(mixed) {
            if(gp) {
                atomic_add_pgrad(gp+o,seed*y);
                #pragma unroll
                for(int j=t;j<D;j+=H)atomic_add_pgrad(gp+v+j,seed*in[m*P+j]);
                tape[size_t(first+m)*F::tape+F::padded+2*H+t]=bar;
            }
        } else {
            R energy=y*p[o];
            #pragma unroll
            for(int j=t;j<D;j+=H)energy+=in[m*P+j]*p[v+j];
            for(int d=16;d;d/=2)energy+=__shfl_down_sync(0xffffffff,energy,d);
            if(!(t&31))partial[m][t/32]=energy;
        }
        in[m*P+t]=bar;
    }
    __syncthreads();
    if constexpr(!mixed)if(t<M && first+t<n) {
        R energy=(partial[t][0]+partial[t][1])+(partial[t][2]+partial[t][3]);
        if constexpr(F::warps==8)energy+=(partial[t][4]+partial[t][5])+(partial[t][6]+partial[t][7]);
        if constexpr(Fixed)e[first+t]=energy;
        else atomic_add_real(e+f,energy);
    }
    const R* wt=w+F::coeff;
    dot<M,H,F::rows,P>(in,wt+P+t,back);
    #pragma unroll
    for(int m=0;m<M;++m) {
        T bar=back[m]*slope[m];
        hidden[m*H+t]=bar;
        if constexpr(mixed)if(gp)tape[size_t(first+m)*F::tape+F::padded+H+t]=bar;
    }
    __syncthreads();
    // In M, both q and the appended embedding extend past the CTA width.
    // The linear readout and S12 pullback apply to descriptor rows only.
    #pragma unroll
    for(int j=t;j<(mixed?F::input:D);j+=H) {
        T dx[M]={};
        dot<M,H,F::rows,H>(hidden,wt+j,dx);
        if(j<D) {
            #pragma unroll
            for(int m=0;m<M;++m)if(first+m<n) {
                R v=p[l.v+D*(method*s+type[m])+j];
                q[size_t(first+m)*D+j]=(dx[m]+seed*v)*stats[D+j];
            }
        } else if constexpr(mixed) {
            if(gp)atomic_add_pgrad(gp+l.emb+32*type[0]+j-D,dx[0]);
        }
    }
}

// The tape is [standardized q (padded), h1, preactivation bars 1 and 2].
// One CTA reduces a frame's atoms into four rows of the merged matrix
// gradient. Composition has no geometric tangent: only the tangent of
// the weight adjoint enters either the expert or the gate pullback.
template<class F,class R> __global__ void frame_grad(FitLayout l,const int* sp,const int* ptr,
        const R* p,const Dual<R>* tape,R* merged) {
    // M's first 426 rows do not end at a tile boundary. Start a new tile
    // for the next layer so each CTA sees just one preactivation adjoint.
    constexpr int H=F::width;
    int t=threadIdx.x,f=blockIdx.y,tile=blockIdx.x;
    bool first=tile<F::first_tiles;
    int j=first?4*tile:F::second+4*(tile-F::first_tiles);
    int end=first?F::second:F::rows;
    R* a=merged+size_t(f)*F::stride+state;
    R dw[4]={};
    for(int i=ptr[f];i<ptr[f+1];++i) {
        const Dual<R>* x=tape+size_t(i)*F::tape;
        Dual<R> bar=x[F::padded+(first?H:2*H)+t];
        #pragma unroll
        for(int r=0;r<4;++r) {
            int u=j+r;
            if(u>=end)continue;
            if(u==end-1)dw[r]+=bar.d;
            else if(!first)dw[r]+=(x[F::padded+u-F::second]*bar).d;
            else if(u<F::desc)dw[r]+=(x[u]*bar).d;
            else dw[r]+=p[l.emb+sp[i]*32+u-F::desc]*bar.d;
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r)if(j+r<end)a[F::coeff+(j+r)*H+t]=dw[r];

    // softmax annihilates a common logit adjoint. Center before reducing
    // so the identical experts of the initial model give exactly zero.
    R base[4];
    #pragma unroll
    for(int r=0;r<4;++r)if(j+r<end)base[r]=p[expert_at<F>(l,j+r,0,t)];
    #pragma unroll
    for(int k=1;k<8;++k) {
        R da=0;
        #pragma unroll
        for(int r=0;r<4;++r)if(j+r<end)
            da+=dw[r]*(p[expert_at<F>(l,j+r,k,t)]-base[r]);
        for(int d=16;d;d/=2)da+=__shfl_down_sync(0xffffffff,da,d);
        // The forward coefficients are dead; use them for warp partials.
        if(!(t&31))a[(tile*F::warps+t/32)*8+k]=da;
    }
}

// One writer per coefficient across the whole pack; accumulate into the
// caller's gradient (including any earlier microbatches) only once.
template<class F,class R> __global__ void expert_grad(int b,FitLayout l,const R* merged,R* gp) {
    int j=blockIdx.x,t=threadIdx.x;
    R sum[8]={};
    for(int f=0;f<b;++f) {
        const R* cache=merged+size_t(f)*F::stride;
        R dw=cache[state+F::coeff+j*F::width+t];
        #pragma unroll
        for(int k=0;k<8;++k)sum[k]+=cache[48+k]*dw;
    }
    #pragma unroll
    for(int k=0;k<8;++k)gp[expert_at<F>(l,j,k,t)]+=sum[k];
}

template<class F,class R> __global__ void gate_grad(FitLayout l,const int* sp,const int* ptr,
        const R* p,const R* merged,R* gp) {
    int f=blockIdx.x,t=threadIdx.x,k=t%8;
    const R* cache=merged+size_t(f)*F::stride;
    R da=0;
    if(k)for(int j=t/8;j<F::warps*F::tiles;j+=4)da+=cache[state+j*8+k];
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
template<class R,bool M=false> inline void prepare_fixed(int n,int s,int h,const int* sp,const R* p,
                                                        R* merged,cudaStream_t st=nullptr) {
    fitting::prepare<fitting::Shape<M>>(n,1,FitLayout(s,h,M),sp,nullptr,p,merged,st);
}

// Nonfixed frames are contiguous atom ranges [ptr[f],ptr[f+1]); each
// evaluation rebuilds its own mixture from the current trainable weights.
// q is consumed and replaced with its raw (before S12) adjoint. No scratch
// allocation, host readback or synchronization during graph capture/replay.
template<bool Fixed,class T,class R,bool M=false> inline void fit(int n,int b,int s,int h,const int* sp,
        const int* frame,const int* head,const int* ptr,const R* p,const R* stats,T* q,R* e,
        const T* de,R* gp,R* merged,T* tape,cudaStream_t st=nullptr) {
    static_assert(!Fixed || std::is_same_v<T,R>);
    using F=fitting::Shape<M>;
    FitLayout l(s,h,M);
    if constexpr(!Fixed)fitting::prepare<F>(n,b,l,sp,ptr,p,merged,st);
    fitting::evaluate<Fixed,F><<<Fixed?(n+3)/4:n,F::width,0,st>>>(n,s,l,sp,frame,head,p,stats,
                                                                    q,e,de,gp,merged,tape);
    if constexpr(std::is_same_v<T,Dual<R>>)if(gp) {
        fitting::frame_grad<F><<<dim3(F::tiles,b),F::width,0,st>>>(l,sp,ptr,p,tape,merged);
        fitting::expert_grad<F><<<F::rows,F::width,0,st>>>(b,l,merged,gp);
        fitting::gate_grad<F><<<b,32,0,st>>>(l,sp,ptr,p,merged,gp);
    }
}
} // namespace mirap
