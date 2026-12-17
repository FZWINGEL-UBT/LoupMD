#pragma once
#include "path_tape.cuh"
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
// in the scalar factor. Fuse the two outer products, then pass each bank
// through the same shared tile for contraction.
// A double dual uses two row panels; its full 50 x 81 tile exceeds 48 KiB.
template<bool Grad,class T> __global__ void send_moments(Graph g,Shape s,Params<T> p,Edge E,
        Routes t,MomentRoutes paths,const Geometry<T>* geo,Scratch<T> z,PathStage tape={}) {
    constexpr int M=sizeof(T)>8 ? 25 : 50,P=81,rows=(M+7)/8,warps=moment_threads/32;
    __shared__ Real<T> buffer[M*P*sizeof(T)/sizeof(Real<T>)];
    T* matrix=reinterpret_cast<T*>(buffer);
    T* a=matrix; T* b=a+M*warps; T* gated=b+P*warps;
    size_t block=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    int K=s.K,i=block/K,k=block%K,h=threadIdx.x,q=h%32,lane=h/32;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*components*K+k;
    auto ei=embedding(g,s,p,i,k);
    T result=0,coord=0;
    for(int row=0;row<components;row+=M) {
        T moment[2][rows][3]={};
        for (int start=g.row[i];start<g.row[i+1];start+=warps) {
            int e=start+lane;
            bool live=e<g.row[i+1] && geo[e].first>=0;
            T f=0,gate=0; size_t src=0;
            if (live) {
                const auto& u=geo[e];
                int j=g.col[e]; src=size_t(j)*components*K+k;
                auto ej=embedding(g,s,p,j,k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
                T w=u.env*att;
                if (!row && !q) coord+=w;
                f=w*r;
                if (E.dynamic>=0) gate=alignment(z.a+dst,z.b+src,u.y,K);
            }
            for(int j=q;j<M;j+=32) {
                T v=live ? z.b[src+(row+j)*K] : T(0);
                a[lane*M+j]=v*f;
                gated[lane*M+j]=v*(f*gate);
            }
            for(int j=q;j<P;j+=32) b[lane*P+j]=live ? geo[e].y[j] : T(0);
            __syncthreads();
            #pragma unroll 2
            for (int r=0;r<warps;++r) {
                T y[3];
                #pragma unroll
                for(int c=0;c<3;++c) {
                    int col=q+c*32;
                    y[c]=col<P ? b[r*P+col] : T(0);
                }
                #pragma unroll
                for(int m=0;m<rows;++m) {
                    int j=lane+m*8;
                    if (j<M) {
                        T v=a[r*M+j],u=gated[r*M+j];
                        #pragma unroll
                        for(int c=0;c<3;++c) {
                            moment[0][m][c]+=v*y[c];
                            moment[1][m][c]+=u*y[c];
                        }
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for(int bank=0;bank<2;++bank) {
            if(bank && E.dynamic<0) break;
            int offset=bank ? E.dynamic : E.stat;
            #pragma unroll
            for(int m=0;m<rows;++m) {
                int j=lane+m*8;
                #pragma unroll
                for(int c=0;c<3;++c) {
                    int col=q+c*32;
                    if (j<M && col<P) matrix[j*P+col]=moment[bank][m][c];
                }
            }
            __syncthreads();
            if constexpr (Grad) {
                constexpr int group=8;
                for (int r=h/group;r-q/group<paths.rows;r+=moment_threads/group) {
                    Real<T> sum=0;
                    if (r<paths.rows) for (int c=paths.row[r]+h%group;c<paths.row[r+1];c+=group) {
                        auto term=paths.terms[c];int pair=term.index-row*P;
                        if (M==components || unsigned(pair)<M*P)
                            sum+=(matrix[pair]*z.dq[dst+term.q*K]).d*Real<T>(term.value);
                    }
                    sum=moment_sum<group>(sum);
                    if (r<paths.rows && !(h%group)) p.add(offset+r*K+k,T(0,sum));
                }
            } else {
                if constexpr (std::is_same_v<T,Dual<float>>) if (tape.values) {
                    result+=cache_paths<send_count,moment_threads>(tape,bank,block,K,offset,p,matrix);
                    __syncthreads();
                    continue;
                }
                int out=h/4;
                if (out<components) for (int c=t.row[out]+h%4;c<t.row[out+1];c+=4) {
                    Term term=t.terms[c];int pair=(term.a-row)*P+term.b;
                    if (M==components || unsigned(pair)<M*P)
                        result+=matrix[pair]*Real<T>(term.value)*p[offset+term.path*K+k];
                }
            }
            __syncthreads();
        }
    }
    if constexpr (!Grad) {
        int out=h/4;
        result=moment_sum<4>(result);
        if (out<components && !(h%4)) z.q[dst+out*K]=result;
        if (!q) matrix[lane]=coord;
        __syncthreads();
        if (!h) {
            for(int r=1;r<warps;++r) coord+=matrix[r];
            z.u[size_t(i)*K+k]=coord;
        }
    }
}
// H_ab is the transpose of the final CG map. For each edge, H Y and H^T B
// give both feature pullbacks, and B^T H Y seeds the radial, count and gate
// derivatives. Mixed reverse has no use for a Cartesian gradient buffer.
template<class T> __global__ void send_pull(Graph g,Shape s,Params<T> p,Edge E,
        MomentRoutes pairs,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    // Reuse H for two edges and gather edge adjoints for both banks
    // together. Split parity panels for dual FP32; dual FP64 also splits
    // the banks so the same kernel always fits the 48 KiB shared limit.
    constexpr int M=sizeof(T)>4 ? 25 : 50,P=81,NB=sizeof(T)>8 ? 1 : 2;
    constexpr int warps=moment_threads/32;
    constexpr int edges=sizeof(T)>4 ? 1 : 2;
    __shared__ Real<T> buffer[(NB*M*P+(P*edges+M)*warps)*sizeof(T)/sizeof(Real<T>)];
    T* H=reinterpret_cast<T*>(buffer);
    size_t block=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    int K=s.K,i=block/K,k=block%K,h=threadIdx.x,q=h%32,lane=h/32;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*components*K+k;
    auto ei=embedding(g,s,p,i,k);
    T* edge=H+NB*M*P;
    T* a=edge+lane*M; T* y=edge+M*warps+lane*P*edges;
    for (int bank=0;bank<1+(E.dynamic>=0);bank+=NB) for(int row=0;row<components;row+=M) {
        T* coeff=edge+components;
        if(h<components) edge[h]=z.dq[dst+h*K];
        if(h<pairs.rows) {
            coeff[h]=p[(bank ? E.dynamic : E.stat)+h*K+k];
            if constexpr (NB>1) coeff[h+pairs.rows]=E.dynamic>=0 ? p[E.dynamic+h*K+k] : 0;
        }
        for (int pair=h;pair<NB*M*P;pair+=moment_threads) H[pair]=T(0);
        __syncthreads();
        for (int panel=row;panel<row+M;panel+=25) {
            int first=panel/25;
            for(int b=pairs.row[first]+lane;b<pairs.row[first+1];b+=warps) {
                auto* route=pairs.terms+pairs.row[3+b];
                auto hdr=route[q];
                if (hdr.q<0) continue;
                T v=0,d=0;
                for(int c=1;c<=hdr.index;++c) {
                    auto term=route[c*32+q];
                    T x=edge[term.q]*Real<T>(term.value);
                    v+=x*coeff[term.index];
                    if constexpr (NB>1) d+=x*coeff[term.index+pairs.rows];
                }
                int at=(panel-row)*P+hdr.q;
                H[at]=v;
                if constexpr (NB>1) H[at+M*P]=d;
            }
        }
        __syncthreads();
        for (int e0=g.row[i]+lane;e0<g.row[i+1];e0+=warps*edges) {
            T da[edges][M/25]={},db[edges][M/25]={};
            bool live[edges];
            #pragma unroll
            for(int t=0;t<edges;++t) {
                int e=e0+t*warps;
                live[t]=e<g.row[i+1] && geo[e].first>=0;
                for(int c=q;c<P;c+=32) y[t*P+c]=live[t] ? geo[e].y[c] : T(0);
            }
            __syncwarp();
            if(q<25) {
                #pragma unroll 9
                for(int c=0;c<P;++c) {
                    #pragma unroll
                    for (int p0=0;p0<M/25;++p0) {
                        int pos=(q+p0*25)*P+c;
                        T u=H[pos],v=NB>1 ? H[pos+M*P] : T(0);
                        #pragma unroll
                        for(int t=0;t<edges;++t) {
                            da[t][p0]+=u*y[t*P+c];
                            db[t][p0]+=v*y[t*P+c];
                        }
                    }
                }
            }
            #pragma unroll
            for(int it=0;it<edges;++it) if(live[it]) {
                int e=e0+it*warps;
                int j=g.col[e];
                size_t src=size_t(j)*components*K+k;
                const auto& u=geo[e];
                for(int m=q;m<M;m+=32) a[m]=z.b[src+(row+m)*K];
                __syncwarp();
                auto ej=embedding(g,s,p,j,k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
                T weight=u.env*att;
                T gate=(NB>1 ? E.dynamic>=0 : bank!=0) ? alignment(z.a+dst,z.b+src,u.y,K) : T(0);
                T f=weight*r;
                T v=0,d=0;
                if(q<25) {
                    #pragma unroll
                    for(int t=0;t<M/25;++t) {
                        int m=q+t*25;
                        T val=bank ? T(0) : da[it][t],dyn=bank ? da[it][t] : db[it][t];
                        v+=val*a[m]; d+=dyn*a[m];
                        atomic_add_num(z.db+src+(row+m)*K,f*(val+gate*dyn));
                    }
                }
                if constexpr (!mixed_v<T>) {
                    T dy[3]={};
                    #pragma unroll 5
                    for(int c=0;c<M;++c) {
                        #pragma unroll
                        for(int t=0;t<3;++t) if(q+t*32<P) {
                            int at=c*P+q+t*32;
                            dy[t]+=(H[at]+gate*H[at+M*P])*a[c];
                        }
                    }
                    for(int t=0;t<3;++t) if(q+t*32<P) atomicAdd(dg[e].y+q+t*32,dy[t]*f);
                }
                T dot=moment_sum<32>(v),dyn=moment_sum<32>(d);
                if(!q) {
                    dot+=gate*dyn;
                    T dw=dot*r;
                    if (!bank && !row) dw+=z.du[size_t(i)*K+k];
                    radial_pull(u,dg,e,p,E.radial+k,K,dot*weight);
                    if constexpr (mixed_v<T>) {
                        T grad=dw*u.env*att*(T(1)-att);
                        p.add(ar,grad*ei); p.add(as,grad*ej);
                        emb_pull(g,s,p,i,k,grad*p[ar]); emb_pull(g,s,p,j,k,grad*p[as]);
                    } else atomicAdd(&dg[e].env,dw*att);
                    if (E.dynamic>=0 && (NB>1 || bank)) {
                        T grad=dyn*f*(T(1)-gate*gate);
                        atomic_add_num(z.da+dst,grad); atomic_add_num(z.db+src,T(2)*grad);
                        for(int m=1;m<=3;++m) {
                            atomic_add_num(z.da+dst+m*K,grad*u.y[m]);
                            atomic_add_num(z.db+src+m*K,-grad*u.y[m]);
                            if constexpr (!mixed_v<T>) atomicAdd(&dg[e].y[m],grad*(z.a[dst+m*K]-z.b[src+m*K]));
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
}
} // namespace f3r::detail
