#pragma once
#include "moments.cuh"
namespace f3r::detail {
// R2 communicates only the invariant sender channel. No directional field,
// bond table or moment workspace is necessary for this control.
template<bool Rev,class T> __global__ void send_scalar(Graph g,Shape s,Params<T> p,Edge E,
        const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    int i=blockIdx.x,K=s.K,k=blockIdx.y*blockDim.x+threadIdx.x;
    if (k>=K) return;
    int ar=E.attention+k,as=ar+K;
    auto ei=embedding(g,s,p,i,k);
    T sum=0,coord=0;
    for (int e=g.row[i];e<g.row[i+1];++e) {
        const auto& u=geo[e]; if (u.first<0) continue;
        int j=g.col[e];
        size_t src=size_t(j)*components*K+k;
        auto ej=embedding(g,s,p,j,k);
        T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),weight=u.env*att;
        T r=radial(u,p,E.radial+k,K),v=z.b[src]*p[E.stat+k];
        if constexpr (!Rev) { sum+=weight*r*v; coord+=weight; }
        else {
            T dy=z.dq[size_t(i)*components*K+k],bar=dy*weight*r;
            T dw=dy*r*v+z.du[size_t(i)*K+k];
            p.add(E.stat+k,bar*z.b[src]);
            atomic_add_num(z.db+src,bar*p[E.stat+k]);
            radial_pull(u,dg,e,p,E.radial+k,K,dy*weight*v);
            if constexpr (mixed_v<T>) {
                T d=dw*u.env*att*(T(1)-att);
                p.add(ar,d*ei); p.add(as,d*ej);
                emb_pull(g,s,p,i,k,d*p[ar]); emb_pull(g,s,p,j,k,d*p[as]);
            } else atomicAdd(&dg[e].env,dw*att);
        }
    }
    if constexpr (!Rev) {
        z.q[size_t(i)*K+k]=sum;
        z.u[size_t(i)*K+k]=coord;
    }
}

// Dual-endpoint bond-axis projectors. P_l=I+Y_l Y_l^T is even on both
// parities. The edge sum is linear in the *outer product* of the projected
// fields, not in either endpoint alone. Contract the 50x50 moment with CG
// once per atom/rank; in reverse its adjoint is shared by all neighbors.

// Pack one entire parity into a warp so both projections need only one
// global load per component. Segments (lengths 1/3/5/7/9) never cross.
template<class T> __device__ T joint_shuffle(T x,int k) {
    constexpr unsigned mask=(1u<<25)-1;
    if constexpr (mixed_v<T>) return T(__shfl_sync(mask,x.v,k),__shfl_sync(mask,x.d,k));
    else return __shfl_sync(mask,x,k);
}
template<class T> __device__ void joint_project(int q,T y,T a,T b,T& pa,T& pb) {
    int l=degree(q),start=l*l,end=start+2*l;
    pa=y*a;pb=y*b;
    #pragma unroll
    for (int s=1;s<=8;s*=2) {
        int src=min(q+s,end);
        T x=joint_shuffle(pa,src),z=joint_shuffle(pb,src);
        if (q+s<=end) {pa+=x;pb+=z;}
    }
    pa=joint_shuffle(pa,start);pb=joint_shuffle(pb,start);
    if (!l) pa=pb=T(0);
}

// One lane per (edge,component) during projection, then each lane streams
// ten entries of the moment. The same moment supplies the joint parameter
// VJP, reducing all edges and magnetic orders before a single path update.
template<bool Grad,class T> __global__ void correlate(Graph g,Shape s,Params<T> p,Edge E,
        Routes t,MomentRoutes paths,const Geometry<T>* geo,Scratch<T> z,PathStage tape={}) {
    constexpr int M=components;
    static_assert(M==50 && moment_threads==256); // two 25-lane parity warps per edge
    __shared__ Real<T> buffer[(M*M+(Grad?M:0))*sizeof(T)/sizeof(Real<T>)];
    T* matrix=reinterpret_cast<T*>(buffer);
    T* a=matrix;
    T* b=a+M*edge_tile;
    int K=s.K,h=threadIdx.x,lane=h/64,r=h%32,q=r+(h%64>=32?25:0);
    size_t block=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    int i=block/K,k=block%K;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    auto ei=embedding(g,s,p,i,k);
    // A 10 x 25 thread grid holds a 5 x 2 register tile per lane.
    T moment[5][2]={};
    if constexpr (Grad) if (h<M) matrix[M*M+h]=z.dq[dst+h*K];
    for (int start=g.row[i];start<g.row[i+1];start+=edge_tile) {
        int e=start+lane;
        if (r<25) {
            T va=0,vb=0;
            if (e<g.row[i+1] && geo[e].first>=0) {
                const auto& u=geo[e];
                int j=g.col[e];
                size_t src=size_t(j)*M*K+k;
                T pa,pb,y=u.y[r],x=z.a[dst+q*K],v=z.b[src+q*K];
                joint_project(r,y,x,v,pa,pb);
                auto ej=embedding(g,s,p,j,k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),rho=radial(u,p,E.radial+k,K);
                va=x+y*pa;
                vb=(v+y*pb)*(u.env*att*rho);
            }
            a[lane*M+q]=va; b[lane*M+q]=vb;
        }
        __syncthreads();
        if (h<250) {
            #pragma unroll
            for (int e0=0;e0<edge_tile;++e0) {
                T b0=b[e0*M+h%25],b1=b[e0*M+h%25+25];
                #pragma unroll
                for (int x=0;x<5;++x) {
                    T v=a[e0*M+h/25+x*10];
                    moment[x][0]+=v*b0;
                    moment[x][1]+=v*b1;
                }
            }
        }
        __syncthreads();
    }
    if (h<250) {
        #pragma unroll
        for (int x=0;x<5;++x) {
            matrix[(h/25+x*10)*M+h%25]=moment[x][0];
            matrix[(h/25+x*10)*M+h%25+25]=moment[x][1];
        }
    }
    __syncthreads();
    if constexpr (Grad) {
        for (int path=h;path<paths.rows;path+=moment_threads) {
            Real<T> sum=0;
            for (int c=paths.row[path];c<paths.row[path+1];++c) {
                auto term=paths.terms[c];
                sum+=(matrix[term.index]*matrix[M*M+term.q]).d*Real<T>(term.value);
            }
            p.add(E.joint+path*K+k,T(0,sum));
        }
    } else {
        int out=h/4;
        T v=0;
        if constexpr (std::is_same_v<T,Dual<float>>) if (tape.values) {
            v=cache_paths<joint_count,moment_threads>(tape,0,block,K,E.joint,p,matrix);
            v=moment_sum<4>(v);
            if (out<M && !(h%4)) z.q[dst+out*K]+=v;
            return;
        }
        if (out<M) for (int c=t.row[out]+h%4;c<t.row[out+1];c+=4) {
            Term term=t.terms[c];
            v+=matrix[term.a*M+term.b]*Real<T>(term.value)*p[E.joint+term.path*K+k];
        }
        v=moment_sum<4>(v);
        if (out<M && !(h%4)) z.q[dst+out*K]+=v;
    }
}

// H[a,b] = sum_q dq[q] CG[q,a,b] theta[path]. Gather the sparse transpose
// once. Then each edge has projected adjoints w H B and w H^T A; the scalar
// weight pullback A^T H B also drives the radial, envelope and attention VJP.
template<class T> __global__ void correlate_pull(Graph g,Shape s,Params<T> p,Edge E,
        MomentRoutes pairs,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    constexpr int M=components,P=M+1; // odd pitch for both matrix orientations
    // Each H load serves two neighbors. Dual<double> keeps the original
    // four-edge tile so the shared array fits below 48 KiB.
    constexpr int W=sizeof(T)>8 ? 1 : 2, tile=W*edge_tile;
    __shared__ Real<T> buffer[(M*P+2*M*tile)*sizeof(T)/sizeof(Real<T>)];
    T* H=reinterpret_cast<T*>(buffer);
    T* a=H+M*P;
    T* b=a+M*tile;
    int K=s.K,h=threadIdx.x,lane=h/64,r=h%32,q=r+(h%64>=32?25:0);
    size_t block=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    int i=block/K,k=block%K;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    // The pair contraction reuses all path weights. Until the projector
    // tile becomes live, its slots hold the row of cotangents and weights.
    // Joint paths occupy [joint,coord); the 50-component CG has 260.
    static_assert(2*M*tile-M>=260);
    if (h<M) a[h]=z.dq[dst+h*K];
    auto weights=reinterpret_cast<Real<T>*>(a+M);
    for (int path=h;path*K<E.coord-E.joint;path+=moment_threads)
        weights[path]=p[E.joint+path*K+k];
    __syncthreads();
    for (int pair=h;pair<M*M;pair+=moment_threads) {
        T v=0;
        for (int c=pairs.row[pair];c<pairs.row[pair+1];++c) {
            auto term=pairs.terms[c];
            v+=a[term.q]*Real<T>(term.value)*weights[term.index];
        }
        H[(pair/M)*P+pair%M]=v;
    }
    __syncthreads();
    auto ei=embedding(g,s,p,i,k);
    a+=lane*M; b+=lane*M;
    T total=0;
    for (int start=g.row[i];start<g.row[i+1];start+=tile) {
        T pa[W]={},pb[W]={},va[W]={},vb[W]={},y[W]={},da[W]={},db[W]={};
        int j[W]; bool active[W];
        #pragma unroll
        for (int t=0;t<W;++t) {
            int e=start+lane+t*edge_tile;
            active[t]=e<g.row[i+1] && geo[e].first>=0 && r<25;
            if (active[t]) {
                j[t]=g.col[e];
                size_t src=size_t(j[t])*M*K+k;
                y[t]=geo[e].y[r];
                T x=z.a[dst+q*K],v=z.b[src+q*K];
                joint_project(r,y[t],x,v,pa[t],pb[t]);
                va[t]=x+y[t]*pa[t]; vb[t]=v+y[t]*pb[t];
            }
            if (r<25) {a[t*M*edge_tile+q]=va[t]; b[t*M*edge_tile+q]=vb[t];}
        }
        __syncthreads();
        if (r<25) {
            #pragma unroll 5
            for (int c=0;c<M;++c) {
                T left=H[q*P+c],right=H[c*P+q];
                #pragma unroll
                for (int t=0;t<W;++t) {
                    da[t]+=left*b[t*M*edge_tile+c]; db[t]+=right*a[t*M*edge_tile+c];
                }
            }
        }
        #pragma unroll
        for (int t=0;t<W;++t) {
            T dot=moment_sum<32>(va[t]*da[t]);
            if (active[t]) {
                int e=start+lane+t*edge_tile;
                size_t src=size_t(j[t])*M*K+k;
                const auto& u=geo[e];
                auto ej=embedding(g,s,p,j[t],k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),rho=radial(u,p,E.radial+k,K);
                T w=u.env*att*rho;
                da[t]=da[t]*w; db[t]=db[t]*w;
                if (!r) {
                    radial_pull(u,dg,e,p,E.radial+k,K,dot*u.env*att);
                    if constexpr (mixed_v<T>) {
                        T d=dot*rho*u.env*att*(T(1)-att);
                        p.add(ar,d*ei); p.add(as,d*ej);
                        emb_pull(g,s,p,i,k,d*p[ar]); emb_pull(g,s,p,j[t],k,d*p[as]);
                    } else atomicAdd(&dg[e].env,dot*att*rho);
                }
                T dpa,dpb;
                joint_project(r,y[t],da[t],db[t],dpa,dpb);
                if constexpr (!mixed_v<T>) if (degree(q)) atomicAdd(&dg[e].y[r],
                    da[t]*pa[t]+db[t]*pb[t]+dpa*z.a[dst+q*K]+dpb*z.b[src+q*K]);
                total+=da[t]+y[t]*dpa;
                atomic_add_num(z.db+src+q*K,db[t]+y[t]*dpb);
            }
        }
        __syncthreads();
    }
    if (r<25) a[q]=total;
    __syncthreads();
    if (!lane && r<25) {
        for (int t=1;t<edge_tile;++t) total+=a[t*M+q];
        z.da[dst+q*K]+=total;
    }
}
// Raw and normalized tensor channels have independent output projections.
// A separate log count protects multiplicity information at all densities.
template<bool Rev,class T> __global__ void aggregate(Shape s,Params<T> p,Edge E,Scratch<T> z,
        const T* x,T* out,const T* dout) {
    int i=blockIdx.x,K=s.K;
    size_t a=size_t(i)*s.W,b=size_t(i)*K;
    for (int q=blockIdx.y;q<components;q+=gridDim.y) {
        int l=irrep(q),w=s.w[l];
        size_t in=a+s.offset(l,q-start(l)),m=b*(s.mode==2 ? 1 : components)+q*K;
        bool active=s.mode!=2 || !q;
        T count=1,logc=0;
        if (!q) {
            for (int k=0;k<K;++k) count+=z.u[b+k]/T(K);
            if constexpr (mixed_v<T>) logc=T(log(count.v),count.d/count.v);
            else logc=log(count);
        }
        if constexpr (!Rev) {
            for (int c=threadIdx.x;c<w;c+=blockDim.x) {
                T v=x[in+c];
                if (active) for (int k=0;k<K;++k) {
                    int off=E.out[l]+k*w+c;
                    T inv=num_rsqrt(T(1)+z.u[b+k]);
                    v+=z.q[m+k]*(Real<T>(.25)*p[off]+inv*p[off+K*w]);
                }
                if (!q) v+=logc*p[E.coord+c];
                out[in+c]=v;
            }
        } else if (active) {
            for (int k=threadIdx.x;k<K;k+=blockDim.x) {
                T inv=num_rsqrt(T(1)+z.u[b+k]),raw=0,norm=0,dc=0;
                for (int c=0;c<w;++c) {
                    int off=E.out[l]+k*w+c;
                    T dy=dout[in+c];
                    raw+=dy*p[off]; norm+=dy*p[off+K*w];
                    p.add(off,dy*z.q[m+k]*Real<T>(.25));
                    p.add(off+K*w,dy*z.q[m+k]*inv);
                    if (!q) {
                        dc+=dy*p[E.coord+c];
                        if (!k) p.add(E.coord+c,dy*logc);
                    }
                }
                z.dq[b*components+q*K+k]=raw*Real<T>(.25)+norm*inv;
                atomic_add_num(z.du+b+k,dc/(count*T(K))-T(.5)*norm*z.q[m+k]*inv*inv*inv);
            }
        }
    }
}
} // namespace f3r::detail
