#pragma once
// Included inside loup_f_g1 after the radial helpers. Scalar/vector transport
// inspired by PaiNN (Schütt, Unke & Gastegger, https://arxiv.org/abs/2102.03150).
// Two channels use the P14 site's learned packets and the four pair filters.
// Modes 1–4 read out an invariant energy. Mode 5 instead transports the
// complete packet through l=2 and feeds the result to the reciprocal PES.
__device__ __forceinline__ bool message_unit(int mode) { return mode==1 || mode==4 || mode==5; }

// Compact messages are (scalar,vector) x 2, then scalar, quadrupole.
// Packets are (3 scalars,2 vectors,quadrupole,2 pads).
__device__ constexpr int packet_slot(int k) {
    return k<4 ? (k ? k+2 : 0) : k<8 ? (k==4 ? 1 : k+1) : k==8 ? 2 : k;
}

// Q u and the adjoint symmetric traceless projection of v ⊗ u, in the
// same orthonormal Cartesian basis as the P14 bilinear form.
template<class T>
__device__ __forceinline__ void q_apply(const T* q, const T* u, T* out) {
    using R=typename ScalarOf<T>::type;
    constexpr R a=R(loup_f::INV_SQRT2_D), b=R(loup_f::INV_SQRT6_D);
    out[0]=a*(q[0]*u[0]+q[2]*u[1]+q[3]*u[2])-b*q[1]*u[0];
    out[1]=a*(q[2]*u[0]-q[0]*u[1]+q[4]*u[2])-b*q[1]*u[1];
    out[2]=a*(q[3]*u[0]+q[4]*u[1])+R(2)*b*q[1]*u[2];
}
template<class T>
__device__ __forceinline__ void q_project(const T* v, const T* u, T* out) {
    using R=typename ScalarOf<T>::type;
    constexpr R a=R(loup_f::INV_SQRT2_D), b=R(loup_f::INV_SQRT6_D);
    out[0]=a*(v[0]*u[0]-v[1]*u[1]);
    out[1]=b*(R(2)*v[2]*u[2]-v[0]*u[0]-v[1]*u[1]);
    out[2]=a*(v[0]*u[1]+v[1]*u[0]);
    out[3]=a*(v[0]*u[2]+v[2]*u[0]);
    out[4]=a*(v[1]*u[2]+v[2]*u[1]);
}

template<class T>
__device__ __forceinline__ T message_direction(int mode, T r2, typename ScalarOf<T>::type inv_rc) {
    // Mode 3 removes just directional transport, retaining both even channels.
    return message_unit(mode) ? num_rsqrt(r2) : mode == 2 ? T(inv_rc) : T(0);
}

template<bool Tensor, class T>
__device__ __forceinline__ void message_add(const T* x, const T* u, const T* f, T* m) {
    #pragma unroll
    for (int k=0;k<2;++k) {
        T proj(0);
        #pragma unroll
        for (int a=0;a<3;++a) {
            T v=x[3+3*k+a];
            proj += u[a]*v;
            m[4*k+1+a] += f[k]*v + f[k+2]*x[k]*u[a];
        }
        m[4*k] += f[k]*x[k] + f[k+2]*proj;
    }
    if constexpr (Tensor) {
        T y[5],qu[3],vu[5],proj(0);
        eval_sh2_num(u[0],u[1],u[2],y);
        q_apply(x+9,u,qu);
        q_project(x+6,u,vu);
        #pragma unroll
        for (int a=0;a<3;++a) m[5+a]+=f[3]*qu[a];
        #pragma unroll
        for (int a=0;a<5;++a) {
            proj+=x[9+a]*y[a];
            m[9+a]+=f[1]*x[9+a]+f[2]*x[2]*y[a]+f[3]*vu[a];
        }
        m[8]+=f[0]*x[2]+f[2]*proj;
    }
}

// Return the filter and direction adjoints of ONE directed message. Sender
// adjoints use compact (s,vx,vy,vz) layout, not the padded P14 layout.
template<bool Tensor, bool Sender, class T>
__device__ __forceinline__ void message_pull(const T* x, const T* u, const T* f, const T* h,
                                             T* hx, T* hf, T* hu) {
    #pragma unroll
    for (int k=0;k<2;++k) {
        T hs=h[4*k], even=hs*x[k], odd(0), ds=hs*f[k];
        #pragma unroll
        for (int a=0;a<3;++a) {
            T hv=h[4*k+1+a], v=x[3+3*k+a], cross=hs*v+hv*x[k];
            even += hv*v;
            odd += cross*u[a];
            hu[a] += f[k+2]*cross;
            if constexpr (Sender) {
                ds += f[k+2]*u[a]*hv;
                hx[4*k+1+a] += f[k]*hv + f[k+2]*u[a]*hs;
            }
        }
        if constexpr (Sender) hx[4*k] += ds;
        hf[k]=even;
        hf[k+2]=odd;
    }
    if constexpr (Tensor) {
        T y[5],hy[5],dq[3],dh[3],p(0);
        eval_sh2_num(u[0],u[1],u[2],y);
        hf[0]+=h[8]*x[2];
        #pragma unroll
        for (int a=0;a<5;++a) {
            hf[1]+=h[9+a]*x[9+a];
            T c=h[8]*x[9+a]+x[2]*h[9+a];
            hf[2]+=c*y[a];
            hy[a]=c*f[2];
        }
        eval_sh2_bwd_num(u[0],u[1],u[2],hy,hu[0],hu[1],hu[2]);
        // d/du of h_v·(Q u) + v·(H_Q u), using symmetric Q and H_Q.
        q_apply(x+9,h+5,dq);
        q_apply(h+9,x+6,dh);
        #pragma unroll
        for (int a=0;a<3;++a) {
            hf[3]+=(dq[a]+dh[a])*u[a];
            hu[a]+=f[3]*(dq[a]+dh[a]);
        }
        if constexpr (Sender) {
            T v[3],q[5];
            q_apply(h+9,u,v);
            q_project(h+5,u,q);
            #pragma unroll
            for (int a=0;a<3;++a) hx[5+a]+=f[3]*v[a];
            #pragma unroll
            for (int a=0;a<5;++a) {
                p+=h[9+a]*y[a];
                hx[9+a]+=f[1]*h[9+a]+f[2]*h[8]*y[a]+f[3]*q[a];
            }
            hx[8]+=f[0]*h[8]+f[2]*p;
        }
    }
}

template<class T>
__device__ __forceinline__ void message_geometry_grad(bool unit, T inv, const T* d, const T* u,
        const T* df, const T* hf, const T* hu, T* g) {
    T radial(0), dot(0);
    #pragma unroll
    for (int k=0;k<4;++k) radial+=hf[k]*df[k];
    if (unit) {
        #pragma unroll
        for (int k=0;k<3;++k) dot+=u[k]*hu[k];
    }
    #pragma unroll
    for (int k=0;k<3;++k) g[k]=T(2)*radial*d[k]+inv*(hu[k]-u[k]*dot);
}

// Reevaluate an invariant local energy after *all* senders have contributed.
// At initialization z-s is m_s + (|v+m_v|²-|v|²)/2. Subtract the unmessaged
// readout so an isolated site has exactly zero change, including its gradients.
template<bool Reverse, class T>
__device__ __forceinline__ T message_site(int mode, const typename ScalarOf<T>::type* p,
        const T* x, T w, T* m, T he, T* hx, T* hw, typename ScalarOf<T>::type* gp) {
    using R=typename ScalarOf<T>::type;
    constexpr R norm=R(0.25); // fixed 1/sqrt(16), no discrete degree at the cutoff
    T energy(0);
    #pragma unroll
    for (int k=0;k<2;++k) {
        const R* b=p+4*k;
        T s=m[4*k]*norm, dot(0), sq(0), v[3];
        #pragma unroll
        for (int a=0;a<3;++a) {
            v[a]=m[4*k+1+a]*norm;
            dot+=v[a]*x[3+3*k+a];
            sq+=v[a]*v[a];
        }
        // Smooth per-channel bound after summation. Keep the small-signal
        // Jacobian and the zero-neighbor limit; do not divide by degree.
        T gain(1);
        if (mode==4) {
            gain=num_rsqrt(T(1)+s*s+sq);
            s*=gain;
            dot*=gain;
            sq*=gain*gain;
            #pragma unroll
            for (int a=0;a<3;++a) v[a]*=gain;
        }
        T z=x[k]+b[0]*s+b[1]*dot+b[2]*sq;
        T y,dy,y0,dy0;
        num_silu_and_der(z,y,dy);
        num_silu_and_der(x[k],y0,dy0);
        energy+=b[3]*(y-y0);
        if constexpr (Reverse) {
            T hy=he*w*b[3], hz=hy*dy;
            hx[k]+=hy*(dy-dy0);
            // y = gain * (s,v); dy/d(s,v) = gain * (I - y y^T).
            // Preserve the projection term in both primal and dual reverse.
            T proj(0);
            if (mode==4) proj=b[0]*s+b[1]*dot+R(2)*b[2]*sq;
            m[4*k]=mode==4 ? norm*hz*gain*(b[0]-s*proj) : hz*(norm*b[0]);
            #pragma unroll
            for (int a=0;a<3;++a) {
                hx[3+3*k+a]+=hz*b[1]*v[a];
                T dv=b[1]*x[3+3*k+a]+R(2)*b[2]*v[a];
                m[4*k+1+a]=norm*hz*(mode==4 ? gain*(dv-v[a]*proj) : dv);
            }
            if constexpr (!std::is_same_v<T,R>) {
                atomic_add_pgrad(gp+4*k, hz*s);
                atomic_add_pgrad(gp+4*k+1, hz*dot);
                atomic_add_pgrad(gp+4*k+2, hz*sq);
                atomic_add_pgrad(gp+4*k+3, he*w*(y-y0));
            }
        }
    }
    if constexpr (Reverse) *hw+=he*energy;
    return w*energy;
}

// Bound the whole message before a per-element equivariant residual.
// The input adjoint already contains the identity path. Reverse overwrites
// the raw sum with dE/dm; no edge tape or second packet adjoint needed.
template<bool Reverse, class T>
__device__ __forceinline__ void tensor_mix(const typename ScalarOf<T>::type* p,
        const T* x, T* m, T* y, const T* h, typename ScalarOf<T>::type* gp) {
    using R=typename ScalarOf<T>::type;
    T norm(16), dot(0), dm[14], dp[8]={};
    #pragma unroll
    for (int a=0;a<14;++a) norm+=m[a]*m[a];
    T inv=num_rsqrt(norm);
    #pragma unroll
    for (int a=0;a<14;++a) {
        int j=packet_slot(a);
        int k=j<3 ? j : j<6 ? 3 : j<9 ? 4 : 5;
        if constexpr (!Reverse) {
            T z=m[a]*p[k];
            if (k==3) z+=m[a+4]*p[6];
            if (k==4) z+=m[a-4]*p[7];
            y[j]=x[j]+inv*z;
        } else {
            dm[a]=h[j]*p[k];
            if (k==3) dm[a]+=h[j+3]*p[7];
            if (k==4) dm[a]+=h[j-3]*p[6];
            dot+=dm[a]*m[a];
            if constexpr (!std::is_same_v<T,R>) {
                dp[k]+=h[j]*m[a];
                if (k==3) dp[6]+=h[j]*m[a+4];
                if (k==4) dp[7]+=h[j]*m[a-4];
            }
        }
    }
    if constexpr (Reverse) {
        dot*=inv*inv;
        #pragma unroll
        for (int a=0;a<14;++a) m[a]=inv*(dm[a]-m[a]*dot);
        if constexpr (!std::is_same_v<T,R>) {
            #pragma unroll
            for (int k=0;k<8;++k) atomic_add_pgrad(gp+k,inv*dp[k]);
        }
    } else y[14]=y[15]=T(0);
}

template<bool Reverse, class T, class R>
__global__ void k_tensor_mix(int n, const int* sp, const R* p, const T* x, T* tape, const T* h, R* gp) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    int off=8*sp[i];
    tensor_mix<Reverse,T>(p+off,x+16*i,tape+14*i,tape+16*n+16*i,
                          Reverse ? h+16*i : nullptr,gp ? gp+off : nullptr);
}

// The training batches carry COO edges. Regenerate the four radial filters
// on reverse rather than retaining O(E) intermediates or their tangents.
template<class T, bool Reverse, class R, bool Tensor=false>
__global__ void k_message_edges(LoupFConfig cfg, int n, const int* left, const int* right,
        const int* frame, const R* displacement, const int* sp, const R* p,
        const R* tangent, const R* strain, const T* x, T* tape, T* hx, R* force, R* virial, R* gp) {
    int e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e>=n) return;
    int i=left[e], j=right[e], b=frame[e];
    T d[3];
    load_edge_d<T>(e,i,j,b,displacement,tangent,strain,d[0],d[1],d[2]);
    T r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    if (num_val(r2)<=R(1e-12) || num_val(r2)>=R(cfg.rc2*cfg.rc2)) return;
    T inv=message_direction(cfg.message_pass,r2,R(1./cfg.rc2));
    T u[3]={d[0]*inv,d[1]*inv,d[2]*inv}, f[4],df[4];
    RadialBasis<T,4> basis;
    eval_s2_rad_edge(cfg,p,1,sp[i],sp[j],r2,basis,f,df);
    constexpr int M=Tensor ? 14 : 8;
    T buf[M]={};
    if constexpr (!Reverse) {
        message_add<Tensor>(x+16*j,u,f,buf);
        #pragma unroll
        for (int a=0;a<M;++a) atomic_add_num(tape+M*i+a,buf[a]);
    } else {
        T hu[3]={},hf[4];
        message_pull<Tensor,true>(x+16*j,u,f,tape+M*i,buf,hf,hu);
        #pragma unroll
        for (int k=0;k<M;++k) atomic_add_num(hx+16*j+packet_slot(k),buf[k]);
        if constexpr (std::is_same_v<T,R>) {
            R g[3];
            message_geometry_grad(message_unit(cfg.message_pass),inv,d,u,df,hf,hu,g);
            #pragma unroll
            for (int a=0;a<3;++a) {
                atomic_add_real(force+3*i+a,g[a]);
                atomic_add_real(force+3*j+a,-g[a]);
                atomic_add_real(virial+6*b+a,g[a]*d[a]);
            }
            atomic_add_real(virial+6*b+3,g[0]*d[1]);
            atomic_add_real(virial+6*b+4,g[0]*d[2]);
            atomic_add_real(virial+6*b+5,g[1]*d[2]);
        } else {
            bwd_s2_rad_params(cfg,p,gp,1,sp[i],sp[j],basis,hf);
        }
    }
}

// Reuse the 80-slot environment adjoint until stage-1 reverse starts.
template<bool Reverse, class T, class R>
T* transport_packet(const LoupFConfig& c, const DevBatch<R>& b, const R* p, const R* tangent,
        const R* strain, T* x, T* tape, T* hx, R* force, R* virial, R* gp) {
    if (c.message_pass!=5 || !b.E2) return x;
    auto edges=[&]() {
        k_message_edges<T,Reverse,R,true><<<(b.E2+127)/128,128>>>(c,b.E2,b.e2_i,b.e2_j,b.e2_fr,
            b.e2_d,b.atom_sp,p,tangent,strain,x,tape,hx,force,virial,gp);
    };
    if constexpr (!Reverse) {
        LFG1_CUDA_CHECK(cudaMemsetAsync(tape,0,size_t(b.N)*14*sizeof(T)));
        edges();
    }
    k_tensor_mix<Reverse,T,R><<<(b.N+127)/128,128>>>(b.N,b.atom_sp,p+c.message_offset(),
        x,tape,hx,gp ? gp+c.message_offset() : nullptr);
    if constexpr (Reverse) edges();
    return tape+16*b.N;
}

template<class T, bool Reverse, class R>
__global__ void k_message_sites(int n, int mode, const int* sp, const int* frame, const R* p, const T* x,
        const T* w, T* tape, const T* he, T* energy, T* hx, T* hw, R* gp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int b=frame[i], off=8*sp[i];
    T e=message_site<Reverse>(mode,p+off,x+16*i,w[i],tape+8*i,Reverse ? he[b] : T(0),
                              Reverse ? hx+16*i : nullptr,Reverse ? hw+i : nullptr,gp ? gp+off : nullptr);
    if (energy) atomic_add_num(energy+b,e);
}

template<class T, bool Reverse, class R>
void run_messages(const LoupFConfig& c, const DevBatch<R>& b, const R* p, const R* tangent,
        const R* strain, const T* x, const T* w, T* tape, const T* he, T* energy,
        T* hx, T* hw, R* force, R* virial, R* gp) {
    if (c.radial_bank()) {
        run_bank<Reverse>(c,b,p,tangent,strain,x,w,tape,he,energy,hx,hw,force,virial,gp);
        return;
    }
    // The stage-1 adjoint buffer is dead until the subsequent site reverse,
    // which overwrites all its inputs. P14/S1-B has 80 slots per atom.
    LFG1_CUDA_CHECK(cudaMemsetAsync(tape,0,size_t(b.N)*8*sizeof(T)));
    auto edges=[&](auto rev) {
        k_message_edges<T,decltype(rev)::value,R><<<(b.E2+127)/128,128>>>(c,b.E2,b.e2_i,b.e2_j,b.e2_fr,
            b.e2_d,b.atom_sp,p,tangent,strain,x,tape,hx,force,virial,gp);
    };
    edges(std::false_type{});
    k_message_sites<T,Reverse,R><<<(b.N+127)/128,128>>>(b.N,c.message_pass,b.atom_sp,b.atom_fr,p+c.message_offset(),
        x,w,tape,he,energy,hx,hw,gp ? gp+c.message_offset() : nullptr);
    if constexpr (Reverse) edges(std::true_type{});
}
