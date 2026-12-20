#pragma once
#include "f4_base.cuh"

namespace loup_f::f4 {
namespace dense {

// Atom-local SIMT. A CTA shares each coefficient across four sites. The
// isolation rows use the same maps as the physical rows, including method
// conditioning; only physical rows participate in the geometric bridge.
constexpr int H=128,E=48,M=4;
template<class N> __device__ __forceinline__ N exchange(N x,int mask) {
    if constexpr(std::is_arithmetic_v<N>)return __shfl_xor_sync(0xffffffff,x,mask);
    else return {__shfl_xor_sync(0xffffffff,x.v,mask),__shfl_xor_sync(0xffffffff,x.d,mask)};
}

template<int Width,class N,class R>
__device__ __forceinline__ void project(const N* x,const R* w,N (&sum)[M]) {
    #pragma unroll 8
    for(int k=0;k<Width;++k) {
        R a=w[k*H+threadIdx.x];
        #pragma unroll
        for(int m=0;m<M;++m)sum[m]+=x[m*Width+k]*a;
    }
}

// Each warp handles one site's scalar context plus, in E/F/G/H, two sets
// of channel weights. Four lanes per output, reducing only within that warp.
template<int C,class N,class R>
__device__ __forceinline__ void send(int first,Layout l,Batch<N,R> b,Tape<N> t,const N* h) {
    int m=threadIdx.x/32,lane=threadIdx.x%32,j=lane%8,i=first+m;
    if(i>=b.nt)return;
    #pragma unroll
    for(int q=0;q<C;q+=8) {
        if(q && i>=b.n)break;
        N a(0);
        #pragma unroll 8
        for(int k=lane/8;k<H;k+=4)a+=h[m*H+k]*b.p[l.wc+k*C+q+j];
        a+=exchange(a,8); a+=exchange(a,16);
        if(lane<8) {
            N y=num_tanh(a+b.p[l.bc+q+j]);
            if(!q)t.c[size_t(i)*8+j]=y;
            else t.vqw[size_t(i)*16+q-8+j]=y;
        }
    }
}

template<bool Local,int C,class N,class R>
__global__ void forward(Layout l,Batch<N,R> b,Tape<N> t) {
    constexpr int extra=Local?E:(C?H:0);
    __shared__ R buf[M*(H+extra)*sizeof(N)/sizeof(R)];
    N* a=reinterpret_cast<N*>(buf);
    N* u=a+M*H;
    int j=threadIdx.x,first=M*blockIdx.x;
    N sum[M];
    #pragma unroll
    for(int m=0;m<M;++m) {
        int i=first+m;
        size_t at=size_t(i)*H+j;
        int method=i<b.nt?b.head(i):0;
        sum[m]=b.p[(Local?l.b1+method*H:l.b2)+j];
        a[m*H+j]=i<b.nt?(Local?t.x:t.h)[at]:N(0);
        if constexpr(Local) {
            if(j<E)u[m*E+j]=i<b.nt?b.p[l.emb+b.sp[i]*E+j]:R(0);
        } else if constexpr(C!=0)u[m*H+j]=i<b.nt?t.y[at]:N(0);
    }
    __syncthreads();
    project<H>(a,b.p+(Local?l.wx:l.wh),sum);
    if constexpr(extra!=0)project<extra>(u,b.p+(Local?l.we:l.wy),sum);
    // Reuse the consumed input tile for either the context or warp partials.
    __syncthreads();
    #pragma unroll
    for(int m=0;m<M;++m) {
        int i=first+m;
        if(i>=b.nt)break;
        size_t at=size_t(i)*H+j;
        N y,dy;
        num_silu_and_der(sum[m],y,dy);
        if constexpr(Local) {
            t.hpre[at]=sum[m]; t.h[at]=y;
            if constexpr(C!=0)a[m*H+j]=y;
        } else {
            t.zpre[at]=sum[m]; t.z[at]=y;
            int row=b.head(i)*H+j;
            N energy=a[m*H+j]*b.p[l.read1+row]+y*b.p[l.read2+row];
            #pragma unroll
            for(int d=16;d;d/=2)energy+=exchange(energy,d);
            if(!(j&31))a[m*H+j]=energy;
        }
    }
    if constexpr(!Local || C)__syncthreads();
    if constexpr(Local && C)send<C>(first,l,b,t,a);
    if constexpr(!Local)if(j<M && first+j<b.nt) {
        const N* part=a+H*j;
        t.energy[first+j]=(part[0]+part[32])+(part[64]+part[96]);
    }
}

// Pull through a row-major [Rows,128] matrix without materializing a
// permanent transpose. The odd pitch avoids a bank conflict on column reads.
template<int Rows,class N,class R>
__device__ __forceinline__ void pull(const N* bar,const R* w,R (&tile)[H][17],N (&sum)[M]) {
    int t=threadIdx.x;
    #pragma unroll 1
    for(int k=0;k<H;k+=16) {
        #pragma unroll
        for(int j=t/16;j<Rows;j+=H/16)tile[j][t%16]=w[j*H+k+t%16];
        __syncthreads();
        if(t<Rows) {
            #pragma unroll
            for(int j=0;j<16;++j) {
                R a=tile[t][j];
                #pragma unroll
                for(int m=0;m<M;++m)sum[m]+=bar[m*H+k+j]*a;
            }
        }
        __syncthreads();
    }
}

// Reverse starts with the readout, then crosses the bridge before local.
// The two activation bars and compact context bars are consumed in place:
// leave d(preactivation) there for the mixed matrix-gradient pass.
template<bool Local,int C,class N,class R>
__global__ void reverse(Layout l,Batch<N,R> b,Tape<N> t) {
    constexpr bool mixed=!std::is_same_v<N,R>;
    __shared__ R buf[M*(H+(Local?C:0))*sizeof(N)/sizeof(R)],tile[H][17];
    N* bar=reinterpret_cast<N*>(buf);
    N* dc=bar+M*H;
    int j=threadIdx.x,first=M*blockIdx.x;
    if constexpr(Local && C) {
        if(j<M*C) {
            int i=first+j/C,k=j%C;
            N v(0);
            if(i<b.n) {
                size_t at=k<8?size_t(i)*8+k:size_t(i)*16+k-8;
                N y=(k<8?t.c:t.vqw)[at];
                N& g=(k<8?t.dc:t.dvqw)[at];
                v=g*(R(1)-y*y);
                if constexpr(mixed) {
                    g=v;
                    atomic_add_pgrad(b.gp+l.bc+k,v);
                }
            }
            dc[j]=v;
        }
        __syncthreads();
    }
    N dh[M]={};
    #pragma unroll
    for(int m=0;m<M;++m) {
        int i=first+m;
        N v(0);
        if(i<b.nt) {
            size_t at=size_t(i)*H+j;
            int row=b.head(i)*H+j;
            N y,slope;
            num_silu_and_der((Local?t.hpre:t.zpre)[at],y,slope);
            if constexpr(Local) {
                v=t.dh[at];
                #pragma unroll
                for(int k=0;k<C;++k)v+=dc[m*C+k]*b.p[l.wc+j*C+k];
            } else {
                N seed=t.denergy[i];
                v=seed*b.p[l.read2+row];
                dh[m]=seed*b.p[l.read1+row];
                if constexpr(mixed) {
                    atomic_add_pgrad(b.gp+l.read1+row,seed*t.h[at]);
                    atomic_add_pgrad(b.gp+l.read2+row,seed*t.z[at]);
                }
            }
            v*=slope;
            if constexpr(mixed) {
                (Local?t.dh:t.dz)[at]=v;
                atomic_add_pgrad(b.gp+(Local?l.b1+row:l.b2+j),v);
            }
        }
        bar[m*H+j]=v;
    }
    __syncthreads();
    pull<H>(bar,b.p+(Local?l.wx:l.wh),tile,dh);
    #pragma unroll
    for(int m=0;m<M;++m)if(first+m<b.nt) {
        size_t at=size_t(first+m)*H+j;
        (Local?t.dx:t.dh)[at]+=dh[m];
    }
    if constexpr(Local && mixed) {
        N de[M]={};
        pull<E>(bar,b.p+l.we,tile,de);
        if(j<E) {
            #pragma unroll
            for(int m=0;m<M;++m)if(first+m<b.nt)
                atomic_add_pgrad(b.gp+l.emb+b.sp[first+m]*E+j,de[m]);
        }
    } else if constexpr(!Local && C) {
        N dy[M]={};
        pull<H>(bar,b.p+l.wy,tile,dy);
        #pragma unroll
        for(int m=0;m<M;++m)if(first+m<b.nt)t.dy[size_t(first+m)*H+j]+=dy[m];
    }
}

// Mixed training only. Each CTA reduces up to 64 atoms into a 16x16
// matrix tile, without per-atom dW storage. Each context tile is 16x8
// so no tile straddles the scalar and angular-weight arrays.
template<bool Local,int C,class N,class R>
__global__ void matrices(Layout l,Batch<N,R> b,Tape<N> t) {
    int task=blockIdx.y;
    bool ctx=task>=16,second=task>=8 && !ctx;
    int width=ctx?C:H,rows=Local && second?E:H;
    int r=16*blockIdx.z+threadIdx.x/8;
    if(r>=rows)return;
    int c=ctx?(task-16)*8+threadIdx.x%8:(task%8)*16+threadIdx.x%8;
    int start=blockIdx.x*64,end=min(start+64,ctx?b.n:b.nt);
    if(start>=end)return;
    const N* input=Local?(ctx?t.h:t.x):(second?t.y:t.h);
    const N* bar=Local?t.dh:t.dz;
    int off=Local?(ctx?l.wc:second?l.we:l.wx):(second?l.wy:l.wh);
    R sum[2][2]={};
    for(int i=start;i<end;++i) {
        N a[2],d[2];
        #pragma unroll
        for(int k=0;k<2;++k) {
            int j=r+8*k;
            if(Local && second)a[k]=b.p[l.emb+E*b.sp[i]+j];
            else a[k]=input[size_t(i)*H+j];
        }
        if(ctx)d[0]=c<8?t.dc[size_t(i)*8+c]:t.dvqw[size_t(i)*16+c-8];
        else { d[0]=bar[size_t(i)*H+c]; d[1]=bar[size_t(i)*H+c+8]; }
        #pragma unroll
        for(int k=0;k<2;++k) {
            sum[k][0]+=(a[k]*d[0]).d;
            if(!ctx)sum[k][1]+=(a[k]*d[1]).d;
        }
    }
    #pragma unroll
    for(int k=0;k<2;++k) {
        R* dest=b.gp+off+(r+8*k)*width+c;
        atomic_add_real(dest,sum[k][0]);
        if(!ctx)atomic_add_real(dest+8,sum[k][1]);
    }
}

template<bool Back,bool Local,int C,class N,class R>
inline void launch(const Layout& l,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    int tiles=(b.nt+M-1)/M;
    if constexpr(!Back)forward<Local,C><<<tiles,H,0,st>>>(l,b,t);
    else {
        reverse<Local,C><<<tiles,H,0,st>>>(l,b,t);
        if constexpr(!std::is_same_v<N,R>) {
            constexpr int tasks=Local?16+C/8:(C?16:8);
            matrices<Local,C><<<dim3((b.nt+63)/64,tasks,8),64,0,st>>>(l,b,t);
        }
    }
}
} // namespace dense

template<bool Back,class N,class R>
inline void local(const Plan& plan,const Layout& l,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    if(plan.angular())dense::launch<Back,true,24>(l,b,t,st);
    else if(plan.bridge())dense::launch<Back,true,8>(l,b,t,st);
    else dense::launch<Back,true,0>(l,b,t,st);
}
template<bool Back,class N,class R>
inline void readout(const Plan& plan,const Layout& l,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    if(plan.bridge())dense::launch<Back,false,8>(l,b,t,st);
    else dense::launch<Back,false,0>(l,b,t,st);
}
} // namespace loup_f::f4
