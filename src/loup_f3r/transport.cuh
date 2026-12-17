#pragma once
#include "local.cuh"
namespace f3r::detail {
// Work in the fixed laboratory basis. The complete B_l x Y_b -> O_L
// expansion, b=|l-L|..l+L, is equivalent to mixing equal magnetic orders
// in a bond frame (Passaro & Zitnick, arXiv:2302.03655, sec. 3). The
// parity test in couplings.hpp also enforces transverse reflection symmetry.
// Endpoint gates interpolate independent operators, not a rescaled message.
template<bool Rev,class T> __global__ void send(Graph g,Shape s,Params<T> p,Edge E,
        Routes bond,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    int i=blockIdx.x,K=s.K;
    int size=s.mode==2 ? K : components*K;
    size_t dst=size_t(i)*components*K;
    for (int h=blockIdx.y*blockDim.x+threadIdx.x;h<size;h+=gridDim.y*blockDim.x) {
        int q=h/K,k=h%K;
        int ar=E.attention+k,as=ar+K;
        auto ei=embedding(g,s,p,i,k);
        T sum=0,coord=0;
        for (int e=g.row[i];e<g.row[i+1];++e) {
            const auto& u=geo[e]; if (u.first<0) continue;
            int j=g.col[e];
            size_t src=size_t(j)*components*K;
            auto ej=embedding(g,s,p,j,k);
            T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),weight=u.env*att;
            T r=radial(u,p,E.radial+k,K),v=0,gate=0,dgate=0,bar=0;
            if constexpr (Rev) bar=z.dq[dst+h]*weight*r;
            if (s.mode==2) {
                v=z.b[src+k]*p[E.stat+k];
                if constexpr (Rev) {
                    p.add(E.stat+k,bar*z.b[src+k]);
                    atomic_add_num(z.db+src+k,bar*p[E.stat+k]);
                }
            } else {
                if (E.dynamic>=0) {
                    T alignment=z.a[dst+k]+T(2)*z.b[src+k];
                    for (int m=1;m<=3;++m)
                        alignment+=u.y[m]*(z.a[dst+m*K+k]-z.b[src+m*K+k]);
                    gate=loup_f_g1::num_tanh(alignment);
                }
                for (int c=bond.row[q];c<bond.row[q+1];++c) {
                    Term t=bond.terms[c];
                    int a=t.a*K+k,w=t.path*K+k;
                    Real<T> factor=Real<T>(t.value);
                    T coeff=p[E.stat+w];
                    if (E.dynamic>=0) coeff+=gate*p[E.dynamic+w];
                    T ab=z.b[src+a]*u.y[t.b]*factor;
                    v+=ab*coeff;
                    if constexpr (Rev) {
                        T dv=bar*coeff*factor;
                        atomic_add_num(z.db+src+a,dv*u.y[t.b]);
                        if constexpr (!mixed_v<T>) atomicAdd(&dg[e].y[t.b],dv*z.b[src+a]);
                        p.add(E.stat+w,bar*ab);
                        if (E.dynamic>=0) {
                            p.add(E.dynamic+w,bar*ab*gate);
                            dgate+=bar*ab*p[E.dynamic+w];
                        }
                    }
                }
                if constexpr (Rev) if (E.dynamic>=0) {
                    T dg0=dgate*(T(1)-gate*gate);
                    atomic_add_num(z.da+dst+k,dg0);
                    atomic_add_num(z.db+src+k,T(2)*dg0);
                    for (int m=1;m<=3;++m) {
                        atomic_add_num(z.da+dst+m*K+k,dg0*u.y[m]);
                        atomic_add_num(z.db+src+m*K+k,-dg0*u.y[m]);
                        if constexpr (!mixed_v<T>) atomicAdd(&dg[e].y[m],dg0*(z.a[dst+m*K+k]-z.b[src+m*K+k]));
                    }
                }
            }
            if constexpr (!Rev) { sum+=weight*r*v; if (!q) coord+=weight; }
            else {
                T dw=z.dq[dst+h]*r*v;
                if (!q) dw+=z.du[size_t(i)*K+k];
                radial_pull(u,dg,e,p,E.radial+k,K,z.dq[dst+h]*weight*v);
                if constexpr (mixed_v<T>) {
                    T da=dw*u.env*att*(T(1)-att);
                    p.add(ar,da*ei); p.add(as,da*ej);
                    emb_pull(g,s,p,i,k,da*p[ar]); emb_pull(g,s,p,j,k,da*p[as]);
                } else atomicAdd(&dg[e].env,dw*att);
            }
        }
        if constexpr (!Rev) {
            z.q[size_t(i)*size+h]=sum;
            if (!q) z.u[size_t(i)*K+k]=coord;
        }
    }
}
// Dual-endpoint bond-axis projectors. P_l=I+Y_l Y_l^T is even on both
// parities. The edge sum is linear in the *outer product* of the projected
// fields, not in either endpoint alone. Contract the 50x50 moment with CG
// once per atom/rank; in reverse its adjoint is shared by all neighbors.
struct JointEntry { int q,index; double value; };
struct JointRoutes { const int* row; const JointEntry* terms; int rows; };
constexpr int joint_tile=4, joint_threads=64*joint_tile;

template<int Width,class T> __device__ T joint_sum(T x) {
    #pragma unroll
    for (int step=Width/2;step;step/=2) {
        if constexpr (mixed_v<T>) {
            x.v+=__shfl_down_sync(0xffffffff,x.v,step,Width);
            x.d+=__shfl_down_sync(0xffffffff,x.d,step,Width);
        } else x+=__shfl_down_sync(0xffffffff,x,step,Width);
    }
    return x;
}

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
        Routes t,JointRoutes paths,const Geometry<T>* geo,Scratch<T> z) {
    constexpr int M=components,N=(M*M+joint_threads-1)/joint_threads;
    __shared__ Real<T> buffer[M*M*sizeof(T)/sizeof(Real<T>)];
    T* matrix=reinterpret_cast<T*>(buffer);
    T* a=matrix;
    T* b=a+M*joint_tile;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    auto ei=embedding(g,s,p,i,k);
    T moment[N]={};
    for (int start=g.row[i];start<g.row[i+1];start+=joint_tile) {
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
            int pair=h+m*joint_threads;
            if (pair<M*M) {
                #pragma unroll
                for (int r=0;r<joint_tile;++r)
                    moment[m]+=a[r*M+pair/M]*b[r*M+pair%M];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m=0;m<N;++m)
        if (h+m*joint_threads<M*M) matrix[h+m*joint_threads]=moment[m];
    __syncthreads();
    if constexpr (Grad) {
        for (int r=h;r<paths.rows;r+=joint_threads) {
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
        v=joint_sum<4>(v);
        if (out<M && !(h%4)) z.q[dst+out*K]+=v;
    }
}

// H[a,b] = sum_q dq[q] CG[q,a,b] theta[path]. Gather the sparse transpose
// once. Then each edge has projected adjoints w H B and w H^T A; the scalar
// weight pullback A^T H B also drives the radial, envelope and attention VJP.
template<class T> __global__ void correlate_pull(Graph g,Shape s,Params<T> p,Edge E,
        JointRoutes pairs,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    constexpr int M=components,P=M+1; // odd pitch for both matrix orientations
    __shared__ Real<T> buffer[(M*P+2*M*joint_tile)*sizeof(T)/sizeof(Real<T>)];
    T* H=reinterpret_cast<T*>(buffer);
    T* a=H+M*P;
    T* b=a+M*joint_tile;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,h=threadIdx.x,q=h%64,lane=h/64;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    for (int pair=h;pair<M*M;pair+=joint_threads) {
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
    for (int start=g.row[i];start<g.row[i+1];start+=joint_tile) {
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
        T dot=joint_sum<32>(va*da);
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
        for (int r=1;r<joint_tile;++r) total+=a[r*M+q];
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
