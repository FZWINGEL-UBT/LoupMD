#pragma once
// Included inside loup_f_g1 after the radial helpers. Scalar/vector transport
// inspired by PaiNN (Schütt, Unke & Gastegger, https://arxiv.org/abs/2102.03150).
// Two channels use the P14 site's learned packets and the four pair filters.
// The only mutable tape is the 8-component sum, overwritten by its adjoint.

__device__ __forceinline__ bool message_unit(int mode) { return mode==1 || mode==4; }

template<class T>
__device__ __forceinline__ T message_direction(int mode, T r2, typename ScalarOf<T>::type inv_rc) {
    // Mode 3 removes just directional transport, retaining both even channels.
    return message_unit(mode) ? num_rsqrt(r2) : mode == 2 ? T(inv_rc) : T(0);
}

template<class T>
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
}

// Return the filter and direction adjoints of ONE directed message. Sender
// adjoints use compact (s,vx,vy,vz) layout, not the padded P14 layout.
template<bool Sender, class T>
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

// The training batches carry COO edges. Regenerate the four radial filters
// on reverse rather than retaining O(E) intermediates or their tangents.
template<class T, bool Reverse, class R>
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
    T buf[8]={};
    if constexpr (!Reverse) {
        message_add(x+16*j,u,f,buf);
        #pragma unroll
        for (int a=0;a<8;++a) atomic_add_num(tape+8*i+a,buf[a]);
    } else {
        T hu[3]={},hf[4];
        message_pull<true>(x+16*j,u,f,tape+8*i,buf,hf,hu);
        #pragma unroll
        for (int k=0;k<2;++k) {
            atomic_add_num(hx+16*j+k,buf[4*k]);
            #pragma unroll
            for (int a=0;a<3;++a) atomic_add_num(hx+16*j+3+3*k+a,buf[4*k+1+a]);
        }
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
