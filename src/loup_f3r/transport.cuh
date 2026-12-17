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
// Dual-endpoint bond-axis projectors. P_l=I+Y_l Y_l^T is an even operator
// on either parity. CG(P_l A_i,P_l' B_j) cannot be commuted through the sum
// over j. One CTA streams a receiver/rank, retaining only this edge's fields.
template<bool Rev,class T> __global__ void correlate(Graph g,Shape s,Params<T> p,Edge E,
        Routes t,const Geometry<T>* geo,Geometry<T>* dg,Scratch<T> z) {
    constexpr int M=components;
    __shared__ Real<T> buffer[(Rev ? 4 : 2)*M*sizeof(T)/sizeof(Real<T>)];
    T* a=reinterpret_cast<T*>(buffer);
    T* b=a+M;
    int i=blockIdx.x,K=s.K,k=blockIdx.y,q=threadIdx.x;
    int l=degree(q),startq=(q/25)*25+l*l;
    int ar=E.attention+k,as=ar+K;
    size_t dst=size_t(i)*M*K+k;
    auto ei=embedding(g,s,p,i,k);
    T sum=0;
    for (int e=g.row[i];e<g.row[i+1];++e) {
        const auto& u=geo[e]; if (u.first<0) continue;
        int j=g.col[e];
        size_t src=size_t(j)*M*K+k;
        T pa=0,pb=0;
        if (l) for (int m=0;m<=2*l;++m) {
            T y=u.y[l*l+m];
            pa+=y*z.a[dst+(startq+m)*K]; pb+=y*z.b[src+(startq+m)*K];
        }
        T y=u.y[q%25];
        a[q]=z.a[dst+q*K]+y*pa;
        b[q]=z.b[src+q*K]+y*pb;
        if constexpr (Rev) a[2*M+q]=b[2*M+q]=T(0);
        __syncthreads();
        auto ej=embedding(g,s,p,j,k);
        T att=num_sigmoid(T(p[ar]*ei+p[as]*ej)),r=radial(u,p,E.radial+k,K);
        T w=u.env*att*r,bar=0,v=0;
        if constexpr (Rev) bar=z.dq[dst+q*K];
        for (int h=t.row[q];h<t.row[q+1];++h) {
            Term path=t.terms[h];
            int weight=E.joint+path.path*K+k;
            Real<T> factor=Real<T>(path.value);
            T ab=a[path.a]*b[path.b]*factor;
            v+=ab*p[weight];
            if constexpr (Rev) {
                T d=bar*w*factor*p[weight];
                atomic_add_num(a+2*M+path.a,d*b[path.b]);
                atomic_add_num(b+2*M+path.b,d*a[path.a]);
                p.add(weight,bar*w*ab);
            }
        }
        __syncthreads();
        if constexpr (!Rev) sum+=w*v;
        else {
            T da=a[2*M+q],db=b[2*M+q],dpa=0,dpb=0;
            if (l) {
                for (int m=0;m<=2*l;++m) {
                    dpa+=a[2*M+startq+m]*u.y[l*l+m];
                    dpb+=b[2*M+startq+m]*u.y[l*l+m];
                }
                if constexpr (!mixed_v<T>) atomicAdd(&dg[e].y[q%25],da*pa+db*pb+
                    dpa*z.a[dst+q*K]+dpb*z.b[src+q*K]);
            }
            atomic_add_num(z.da+dst+q*K,da+y*dpa);
            atomic_add_num(z.db+src+q*K,db+y*dpb);
            radial_pull(u,dg,e,p,E.radial+k,K,bar*v*u.env*att);
            if constexpr (mixed_v<T>) {
                T d=bar*v*r*u.env*att*(T(1)-att);
                p.add(ar,d*ei); p.add(as,d*ej);
                emb_pull(g,s,p,i,k,d*p[ar]); emb_pull(g,s,p,j,k,d*p[as]);
            } else atomicAdd(&dg[e].env,bar*v*att*r);
            __syncthreads();
        }
    }
    if constexpr (!Rev) z.q[dst+q*K]+=sum;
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
