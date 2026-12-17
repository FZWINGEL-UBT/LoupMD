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

template<class T> __device__ void joint_project(const Geometry<T>& u,int q,int K,
        const T* a,const T* b,T& pa,T& pb) {
    int l=degree(q),startq=(q/25)*25+l*l;
    pa=pb=T(0);
    if (l) for (int m=0;m<=2*l;++m) {
        T y=u.y[l*l+m];
        pa+=y*a[(startq+m)*K]; pb+=y*b[(startq+m)*K];
    }
}

// One lane per (edge,component) during projection, then each lane streams
// ten entries of the moment. The same moment supplies the joint parameter
// VJP, reducing all edges and magnetic orders before a single path update.
template<bool Grad,class T> __global__ void correlate(Graph g,Shape s,Params<T> p,Edge E,
        Routes t,MomentRoutes paths,const Geometry<T>* geo,Scratch<T> z) {
    constexpr int M=components,N=(M*M+moment_threads-1)/moment_threads;
    __shared__ Real<T> buffer[M*M*sizeof(T)/sizeof(Real<T>)];
    T* matrix=reinterpret_cast<T*>(buffer);
    T* a=matrix;
    T* b=a+M*edge_tile;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    auto ei=embedding(g,s,p,i,k);
    T moment[N]={};
    for (int start=g.row[i];start<g.row[i+1];start+=edge_tile) {
        int e=start+lane;
        if (q<M) {
            T va=0,vb=0;
            if (e<g.row[i+1] && geo[e].first>=0) {
                const auto& u=geo[e];
                int j=g.col[e];
                size_t src=size_t(j)*M*K+k;
                T pa,pb;
                joint_project(u,q,K,z.a+dst,z.b+src,pa,pb);
                auto ej=embedding(g,s,p,j,k);
                T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
                T y=u.y[q%25];
                va=z.a[dst+q*K]+y*pa;
                vb=(z.b[src+q*K]+y*pb)*(u.env*att*r);
            }
            a[lane*M+q]=va; b[lane*M+q]=vb;
        }
        __syncthreads();
        #pragma unroll
        for (int m=0;m<N;++m) {
            int pair=h+m*moment_threads;
            if (pair<M*M) {
                #pragma unroll
                for (int r=0;r<edge_tile;++r)
                    moment[m]+=a[r*M+pair/M]*b[r*M+pair%M];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m=0;m<N;++m)
        if (h+m*moment_threads<M*M) matrix[h+m*moment_threads]=moment[m];
    __syncthreads();
    if constexpr (Grad) {
        for (int r=h;r<paths.rows;r+=moment_threads) {
            Real<T> sum=0;
            for (int c=paths.row[r];c<paths.row[r+1];++c) {
                auto term=paths.terms[c];
                sum+=(matrix[term.index]*z.dq[dst+term.q*K]).d*Real<T>(term.value);
            }
            p.add(E.joint+r*K+k,T(0,sum));
        }
    } else {
        int out=h/4;
        T v=0;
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
    __shared__ Real<T> buffer[(M*P+2*M*edge_tile)*sizeof(T)/sizeof(Real<T>)];
    T* H=reinterpret_cast<T*>(buffer);
    T* a=H+M*P;
    T* b=a+M*edge_tile;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    for (int pair=h;pair<M*M;pair+=moment_threads) {
        T v=0;
        for (int c=pairs.row[pair];c<pairs.row[pair+1];++c) {
            auto term=pairs.terms[c];
            v+=z.dq[dst+term.q*K]*Real<T>(term.value)*p[E.joint+term.index*K+k];
        }
        H[(pair/M)*P+pair%M]=v;
    }
    auto ei=embedding(g,s,p,i,k);
    a+=lane*M; b+=lane*M;
    T total=0;
    for (int start=g.row[i];start<g.row[i+1];start+=edge_tile) {
        int e=start+lane;
        bool active=e<g.row[i+1] && geo[e].first>=0 && q<M;
        int j=active ? g.col[e] : 0;
        size_t src=size_t(j)*M*K+k;
        T pa=0,pb=0,va=0,vb=0,y=0;
        if (active) {
            const auto& u=geo[e];
            joint_project(u,q,K,z.a+dst,z.b+src,pa,pb);
            y=u.y[q%25];
            va=z.a[dst+q*K]+y*pa; vb=z.b[src+q*K]+y*pb;
            a[q]=va; b[q]=vb;
        }
        __syncthreads();
        T da=0,db=0;
        if (active) {
            #pragma unroll 5
            for (int c=0;c<M;++c) {
                da+=H[q*P+c]*b[c]; db+=H[c*P+q]*a[c];
            }
        }
        __syncthreads();
        T dot=moment_sum<32>(va*da);
        if (active) {
            const auto& u=geo[e];
            auto ej=embedding(g,s,p,j,k);
            T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
            T w=u.env*att*r;
            a[q]=da=da*w; b[q]=db=db*w;
            if (!(q%32)) {
                radial_pull(u,dg,e,p,E.radial+k,K,dot*u.env*att);
                if constexpr (mixed_v<T>) {
                    T d=dot*r*u.env*att*(T(1)-att);
                    p.add(ar,d*ei); p.add(as,d*ej);
                    emb_pull(g,s,p,i,k,d*p[ar]); emb_pull(g,s,p,j,k,d*p[as]);
                } else atomicAdd(&dg[e].env,dot*att*r);
            }
        }
        __syncthreads();
        if (active) {
            T dpa,dpb;
            joint_project(geo[e],q,1,a,b,dpa,dpb);
            if constexpr (!mixed_v<T>) if (degree(q)) atomicAdd(&dg[e].y[q%25],
                da*pa+db*pb+dpa*z.a[dst+q*K]+dpb*z.b[src+q*K]);
            total+=da+y*dpa;
            atomic_add_num(z.db+src+q*K,db+y*dpb);
        }
        __syncthreads();
    }
    if (q<M) a[q]=total;
    __syncthreads();
    if (!lane && q<M) {
        for (int r=1;r<edge_tile;++r) total+=a[r*M+q];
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
