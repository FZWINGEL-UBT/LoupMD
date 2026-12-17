#pragma once
#include "local.cuh"
namespace f3r::detail {
struct MomentEntry { int q,index; double value; };
struct MomentRoutes { const int* row; const MomentEntry* terms; int rows; };
constexpr int edge_tile=4,moment_threads=64*edge_tile;

template<int Width,class T> __device__ T moment_sum(T x) {
    #pragma unroll
    for (int step=Width/2;step;step/=2) {
        if constexpr (mixed_v<T>) {
            x.v+=__shfl_down_sync(0xffffffff,x.v,step,Width);
            x.d+=__shfl_down_sync(0xffffffff,x.d,step,Width);
        } else x+=__shfl_down_sync(0xffffffff,x,step,Width);
    }
    return x;
}

// Work in the fixed laboratory basis. The complete B_l x Y_b -> O_L
// expansion, b=|l-L|..l+L, is equivalent to mixing equal magnetic orders
// in a bond frame (Passaro & Zitnick, arXiv:2302.03655, sec. 3). The
// parity test in couplings.hpp also enforces transverse reflection symmetry.
// Endpoint gates interpolate independent operators, not a rescaled message.
template<class T> __device__ T alignment(const T* a,const T* b,const T* y,int K) {
    T v=a[0]+T(2)*b[0];
    for (int m=1;m<=3;++m) v+=y[m]*(a[m*K]-b[m*K]);
    return loup_f_g1::num_tanh(v);
}
// M_ab = sum_j w_ij r_ij B_ja Y_b. A second bank includes the edge gate
// in the scalar factor, before summation. Only one bank is live at a time.
// A double dual uses two row panels; its full 50 x 81 tile exceeds 48 KiB.
template<bool Grad,class T> __global__ void send_moments(Graph g,Shape s,Params<T> p,Edge E,
        Routes t,MomentRoutes paths,const Geometry<T>* geo,Scratch<T> z) {
    constexpr int M=sizeof(T)>8 ? 25 : 50,P=81,N=(M*P+moment_threads-1)/moment_threads;
    __shared__ Real<T> buffer[M*P*sizeof(T)/sizeof(Real<T>)];
    T* matrix=reinterpret_cast<T*>(buffer);
    T* a=matrix; T* b=a+M*edge_tile;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*components*K+k;
    auto ei=embedding(g,s,p,i,k);
    T result=0,coord=0;
    for (int bank=0;bank<1+(E.dynamic>=0);++bank) for(int row=0;row<components;row+=M) {
        int offset=bank ? E.dynamic : E.stat;
        T moment[N]={};
        for (int start=g.row[i];start<g.row[i+1];start+=edge_tile) {
            int e=start+lane;
            bool live=e<g.row[i+1] && geo[e].first>=0;
            T va=0,vb=0,vc=0;
            if (live) {
                const auto& u=geo[e];
                vb=u.y[q]; if (q<P-64) vc=u.y[q+64];
                if(q<M) {
                    int j=g.col[e]; size_t src=size_t(j)*components*K+k;
                    auto ej=embedding(g,s,p,j,k);
                    T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
                    T w=u.env*att;
                    if (!bank && !row && !q) coord+=w;
                    T f=w*r;
                    if (bank) f*=alignment(z.a+dst,z.b+src,u.y,K);
                    va=z.b[src+(row+q)*K]*f;
                }
            }
            if (q<M) a[lane*M+q]=va;
            b[lane*P+q]=vb;
            if (q<P-64) b[lane*P+q+64]=vc;
            __syncthreads();
            #pragma unroll
            for (int m=0;m<N;++m) {
                int pair=h+m*moment_threads;
                if (pair<M*P) {
                    #pragma unroll
                    for (int r=0;r<edge_tile;++r)
                        moment[m]+=a[r*M+pair/P]*b[r*P+pair%P];
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int m=0;m<N;++m)
            if (h+m*moment_threads<M*P) matrix[h+m*moment_threads]=moment[m];
        __syncthreads();
        if constexpr (Grad) {
            for (int r=h;r<paths.rows;r+=moment_threads) {
                Real<T> sum=0;
                for (int c=paths.row[r];c<paths.row[r+1];++c) {
                    auto term=paths.terms[c];int pair=term.index-row*P;
                    if (M==components || unsigned(pair)<M*P)
                        sum+=(matrix[pair]*z.dq[dst+term.q*K]).d*Real<T>(term.value);
                }
                p.add(offset+r*K+k,T(0,sum));
            }
        } else {
            int out=h/4;
            if (out<components) for (int c=t.row[out]+h%4;c<t.row[out+1];c+=4) {
                Term term=t.terms[c];int pair=(term.a-row)*P+term.b;
                if (M==components || unsigned(pair)<M*P)
                    result+=matrix[pair]*Real<T>(term.value)*p[offset+term.path*K+k];
            }
        }
        __syncthreads();
    }
    if constexpr (!Grad) {
        int out=h/4;
        result=moment_sum<4>(result);
        if (out<components && !(h%4)) z.q[dst+out*K]=result;
        if (!q) matrix[lane]=coord;
        __syncthreads();
        if (!h) {
            for(int r=1;r<edge_tile;++r) coord+=matrix[r];
            z.u[size_t(i)*K+k]=coord;
        }
    }
}
// H_ab is the transpose of the final CG map. For each edge, H Y and H^T B
// give both feature pullbacks, and B^T H Y seeds the radial, count and gate
// derivatives. Mixed reverse has no use for a Cartesian gradient buffer.
template<class T> __global__ void send_pull(Graph g,Shape s,Params<T> p,Edge E,
        MomentRoutes pairs,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    constexpr int M=sizeof(T)>8 ? 25 : 50,P=81;
    __shared__ Real<T> buffer[(M*P+(P+M)*edge_tile)*sizeof(T)/sizeof(Real<T>)];
    T* H=reinterpret_cast<T*>(buffer);
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*components*K+k;
    auto ei=embedding(g,s,p,i,k);
    T* a=H+M*P+lane*M; T* y=H+M*P+M*edge_tile+lane*P;
    for (int bank=0;bank<1+(E.dynamic>=0);++bank) for(int row=0;row<components;row+=M) {
        int offset=bank ? E.dynamic : E.stat;
        for(int pair=h;pair<M*P;pair+=moment_threads) {
            T v=0;
            for(int c=pairs.row[row*P+pair];c<pairs.row[row*P+pair+1];++c) {
                auto term=pairs.terms[c];
                v+=z.dq[dst+term.q*K]*Real<T>(term.value)*p[offset+term.index*K+k];
            }
            H[pair]=v;
        }
        for (int start=g.row[i];start<g.row[i+1];start+=edge_tile) {
            int e=start+lane;
            bool live=e<g.row[i+1] && geo[e].first>=0;
            int j=live ? g.col[e] : 0;
            size_t src=size_t(j)*components*K+k;
            T va=0;
            if (live) {
                if (q<M) a[q]=va=z.b[src+(row+q)*K];
                y[q]=geo[e].y[q];
                if (q<P-64) y[q+64]=geo[e].y[q+64];
            }
            __syncthreads();
            T da=0,dy=0,dy2=0;
            if (live) {
                if (q<M) {
                    #pragma unroll 9
                    for(int c=0;c<P;++c) da+=H[q*P+c]*y[c];
                }
                if constexpr (!mixed_v<T>) {
                    #pragma unroll 5
                    for(int c=0;c<M;++c) {
                        dy+=H[c*P+q]*a[c];
                        if (q<P-64) dy2+=H[c*P+q+64]*a[c];
                    }
                }
            }
            T dot=moment_sum<32>(va*da);
            if (live) {
                const auto& u=geo[e];
                auto ej=embedding(g,s,p,j,k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
                T weight=u.env*att;
                T gate=bank ? alignment(z.a+dst,z.b+src,u.y,K) : T(1);
                T f=weight*r*gate;
                if (q<M) atomic_add_num(z.db+src+(row+q)*K,da*f);
                if constexpr (!mixed_v<T>) {
                    atomicAdd(dg[e].y+q,dy*f);
                    if(q<P-64) atomicAdd(dg[e].y+q+64,dy2*f);
                }
                if (!(q%32) && q<M) {
                    T dw=dot*gate*r;
                    if (!bank && !row && !q) dw+=z.du[size_t(i)*K+k];
                    radial_pull(u,dg,e,p,E.radial+k,K,dot*gate*weight);
                    if constexpr (mixed_v<T>) {
                        T d=dw*u.env*att*(T(1)-att);
                        p.add(ar,d*ei); p.add(as,d*ej);
                        emb_pull(g,s,p,i,k,d*p[ar]); emb_pull(g,s,p,j,k,d*p[as]);
                    } else atomicAdd(&dg[e].env,dw*att);
                    if(bank) {
                        T d=dot*weight*r*(T(1)-gate*gate);
                        atomic_add_num(z.da+dst,d); atomic_add_num(z.db+src,T(2)*d);
                        for(int m=1;m<=3;++m) {
                            atomic_add_num(z.da+dst+m*K,d*u.y[m]);
                            atomic_add_num(z.db+src+m*K,-d*u.y[m]);
                            if constexpr (!mixed_v<T>) atomicAdd(&dg[e].y[m],d*(z.a[dst+m*K]-z.b[src+m*K]));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}
} // namespace f3r::detail
