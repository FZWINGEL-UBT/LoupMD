#pragma once
// Inside loup_f_g1. Directional sender projections and environment products:
// Schütt et al., PaiNN §3 (arXiv:2102.03150), Batatia et al., MACE §3
// (arXiv:2206.07697). Here four independent axial projections each feed
// three learned radial functions. This replaces, not augments, the B2 pair.
constexpr int RANK_SLOTS=9, BANK_MOMENTS=4*RANK_SLOTS;

template<class T>
__device__ __forceinline__ void bank_project(const T* x,const T* y,T* a) {
    a[0]=T(1);
    #pragma unroll
    for (int c=0;c<3;++c) a[c+1]=x[c];
    #pragma unroll
    for (int c=0;c<2;++c) {
        a[c+4]=T(0);
        #pragma unroll
        for (int k=0;k<3;++k) a[c+4]+=x[3+3*c+k]*y[1+k];
    }
    a[6]=T(0);
    #pragma unroll
    for (int k=0;k<5;++k) a[6]+=x[9+k]*y[4+k];
}

template<class T>
__device__ __forceinline__ T bank_dot(const typename ScalarOf<T>::type* p,const T* a) {
    T z(0);
    #pragma unroll
    for (int k=0;k<7;++k) z+=p[k]*a[k];
    return z;
}

// Motivated by adaptive edge aggregation in DPA4 (arXiv:2606.02419).
// Here each bank competes over neighbors via a smooth shell mean, not
// softmax. This keeps both geometry passes fused. f0 carries pair chemistry.
template<class T>
__device__ __forceinline__ T bank_attention(const typename ScalarOf<T>::type* key,
                                            const T* a,T f0,T& slope) {
    T s=bank_dot(key,a)+key[7]*f0;
    T inv=num_rsqrt(T(1)+s*s);
    slope=inv*inv*inv;
    return T(1)+s*inv;
}

// y=(1,u,Y2(u)). Each channel carries a scalar, a polar vector and a
// traceless tensor. Never contract different ranks into one edge scalar
// before pooling over the neighbors.
template<bool Attention,class T>
__device__ __forceinline__ void bank_add(const T* x,const T* y,const T* f,
        const typename ScalarOf<T>::type* theta,T shell,T* m) {
    T a[7]; bank_project(x,y,a);
    #pragma unroll
    for (int c=0;c<4;++c) {
        T z=bank_dot(theta+16*c,a);
        if constexpr (Attention) {
            T slope,g=bank_attention(theta+64+8*c,a,f[3*c],slope);
            z*=g;
            m[38+c]+=shell*g;
        }
        #pragma unroll
        for (int k=0;k<9;++k) m[9*c+k]+=z*f[3*c+(k==0?0:k<4?1:2)]*y[k];
    }
}

// Reverse one directed convolution. h is the adjoint of the receiver's
// aggregated moments. The returned hy includes both uses of the same axis.
template<bool Sender,bool Attention,class T,class R>
__device__ __forceinline__ void bank_pull(const T* x,const T* y,const T* f,const R* theta,
        const T* h,T shell,T* hx,T* hf,T* hy,T& hs,R* gt) {
    T a[7],ha[7]={}; bank_project(x,y,a);
    #pragma unroll
    for (int c=0;c<4;++c) {
        T value=bank_dot(theta+16*c,a),z=value,hz(0),gate(1),slope(0);
        if constexpr (Attention) {
            gate=bank_attention(theta+64+8*c,a,f[3*c],slope);
            z*=gate;
        }
        T dots[3]={};
        #pragma unroll
        for (int k=0;k<9;++k) {
            int l=k==0?0:k<4?1:2;
            T adj=h[9*c+k];
            dots[l]+=adj*y[k];
            if constexpr (std::is_same_v<T,R>) if (k) hy[k]+=adj*z*f[3*c+l];
        }
        #pragma unroll
        for (int l=0;l<3;++l) {
            hf[3*c+l]=z*dots[l];
            hz+=f[3*c+l]*dots[l];
        }
        if constexpr (Attention) {
            const R* key=theta+64+8*c;
            T score=(hz*value+h[38+c]*shell)*slope;
            hs+=h[38+c]*gate;
            hf[3*c]+=score*key[7];
            hz*=gate;
            #pragma unroll
            for (int k=1;k<7;++k) ha[k]+=key[k]*score;
            if constexpr (!std::is_same_v<T,R>) {
                R row[8];
                #pragma unroll
                for (int k=0;k<7;++k) row[k]=(score*a[k]).d;
                row[7]=(score*f[3*c]).d;
                add_shared_gradient(__activemask()==0xffffffffu,gt+64+8*c,row);
            }
        }
        #pragma unroll
        for (int k=1;k<7;++k) ha[k]+=theta[16*c+k]*hz;
        if constexpr (!std::is_same_v<T,R>) {
            R row[8]={};
            #pragma unroll
            for (int k=0;k<7;++k) row[k]=(hz*a[k]).d;
            add_shared_gradient(__activemask()==0xffffffffu,gt+16*c,row);
        }
    }
    if constexpr (Sender) {
        #pragma unroll
        for (int k=0;k<3;++k) hx[k]+=ha[1+k];
    }
    #pragma unroll
    for (int k=0;k<11;++k) {
        int j=k<6?1+k%3:k-2;
        T w=ha[4+(k<6?k/3:2)];
        if constexpr (Sender) hx[3+k]+=w*y[j];
        if constexpr (std::is_same_v<T,R>) hy[j]+=w*x[3+k];
    }
}

template<class R>
__device__ __forceinline__ void bank_geometry(const R* y,R* hy,R inv,const R* d,R radial,R* g) {
    eval_sh2_bwd_num(y[1],y[2],y[3],hy+4,hy[1],hy[2],hy[3]);
    R dot=y[1]*hy[1]+y[2]*hy[2]+y[3]*hy[3];
    #pragma unroll
    for (int k=0;k<3;++k) g[k]=R(2)*radial*d[k]+inv*(hy[k+1]-dot*y[k+1]);
}

// Concentrate smooth coordination on the nearer shells. Derivative wrt r².
template<class T,class R>
__device__ __forceinline__ T bank_shell(T r2,R inv_rc2,T& derivative) {
    T t=T(1)-r2*inv_rc2,t3=t*t*t;
    derivative=-R(5)*inv_rc2*t3*t;
    return t3*t*t;
}

// Four independent nonlinear site channels. The angular self-contractions
// include cross-neighbor products; the local P14 packet also enters as a
// receiver. Overwrite each primal moment only after its last use.
template<bool Reverse,bool Chem,bool Attention,class T,class R>
__device__ __forceinline__ T bank_site(const R* theta,const R* cond,const T* x,T w,T* m,
                                        T he,T* hx,T* hw,R* gt,R* gc) {
    T e(0),d(0),p(0),id(0),ip(0),hd(0),hp(0),hcount(0);
    if constexpr (Chem) {
        id=T(1)/(T(4)+m[36]); ip=T(1)/(T(1)+m[36]);
        d=m[36]*id; p=m[37]*ip;
    }
    #pragma unroll 1
    for (int c=0;c<4;++c) {
        const R* a=theta+16*c;
        T* b=m+9*c;
        // Identity when scores vanish, finite in vacuum and across the cutoff.
        T scale(1),inv_sum(0);
        if constexpr (Attention) {
            inv_sum=T(1)/(T(1)+m[38+c]);
            scale=(T(1)+m[36])*inv_sum;
            #pragma unroll
            for (int k=0;k<9;++k) b[k]*=scale;
        }
        T coeff[9],dot(0),norm(0);
        coeff[0]=T(a[7]);
        #pragma unroll
        for (int k=0;k<3;++k) {
            coeff[0]+=a[8+k]*x[k];
            coeff[k+1]=a[11]*x[3+k]+a[12]*x[6+k];
        }
        #pragma unroll
        for (int k=0;k<5;++k) coeff[k+4]=a[13]*x[9+k];
        #pragma unroll
        for (int k=0;k<9;++k) { dot+=b[k]*coeff[k]; norm+=b[k]*b[k]; }
        T inv=num_rsqrt(T(4)+norm),z=(dot+a[14]*norm*inv)*inv;
        T y,dy; num_silu_and_der(z,y,dy);
        T gate(1),t(0);
        if constexpr (Chem) {
            t=num_tanh(T(cond[3*c])+cond[3*c+1]*d+cond[3*c+2]*p);
            gate+=t;
        }
        e+=a[15]*gate*y;
        if constexpr (Reverse) {
            T hz=he*w*a[15]*gate*dy;
            if constexpr (Chem) {
                T u=he*w*a[15]*y*(T(1)-t*t);
                hd+=u*cond[3*c+1]; hp+=u*cond[3*c+2];
                if constexpr (!std::is_same_v<T,R>) {
                    atomic_add_pgrad(gc+3*c,u);atomic_add_pgrad(gc+3*c+1,u*d);atomic_add_pgrad(gc+3*c+2,u*p);
                }
            }
            T hdot=hz*inv,hnorm=hdot*inv*inv*(R(8)*a[14]*inv-dot);
            if constexpr (!std::is_same_v<T,R>) {
                T vec[7]; bank_project(x,b,vec);
                R row[8];
                #pragma unroll
                for (int k=0;k<7;++k) row[k]=(hdot*vec[k]*(k<4?b[0]:T(1))).d;
                row[7]=(hdot*norm*inv).d;
                atomic_add_pgrad(gt+16*c+15,he*w*gate*y);
                add_shared_gradient(__activemask()==0xffffffffu,gt+16*c+7,row);
            }
            #pragma unroll
            for (int k=0;k<3;++k) {
                hx[k]+=hdot*a[8+k]*b[0];
                hx[3+k]+=hdot*a[11]*b[1+k]; hx[6+k]+=hdot*a[12]*b[1+k];
            }
            #pragma unroll
            for (int k=0;k<5;++k) hx[9+k]+=hdot*a[13]*b[4+k];
            if constexpr (Attention) {
                T hlog=hdot*dot+hnorm*norm;
                hcount+=hlog*ip;
                m[38+c]=-hlog*inv_sum;
            }
            #pragma unroll
            for (int k=0;k<9;++k) b[k]=scale*(hdot*coeff[k]+hnorm*b[k]);
        }
    }
    if constexpr (Reverse) {
        *hw=he*e;
        if constexpr (Chem) { m[36]=R(4)*id*id*hd-hp*p*ip+hcount; m[37]=hp*ip; }
    }
    return w*e;
}

// COO batches already include both directed images. Recompute the analytic
// filters in reverse, storing only atom sums in the dead Stage-1 adjoint.
template<bool Reverse,bool Attention,class T,class R>
__global__ void k_bank_edges(LoupFConfig cfg,int n,const int* left,const int* right,
        const int* frame,const R* disp,const int* sp,const R* p,const R* tangent,const R* strain,
        const T* x,T* tape,T* hx,R* force,R* virial,R* gp) {
    constexpr bool primal=std::is_same_v<T,R>;
    int e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e>=n) return;
    int i=left[e],j=right[e],b=frame[e],zi=sp[i],zj=sp[j];
    T d[3];load_edge_d<T>(e,i,j,b,disp,tangent,strain,d[0],d[1],d[2]);
    T r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    if (num_val(r2)<=R(1e-12) || num_val(r2)>=R(cfg.rc2*cfg.rc2)) return;
    T inv=num_rsqrt(r2),y[9]={T(1),d[0]*inv,d[1]*inv,d[2]*inv};
    eval_sh2_num(y[1],y[2],y[3],y+4);
    R inv2=R(1/(cfg.rc2*cfg.rc2));
    T phi[G1_NB],dphi[G1_NB],f[12],slope[12],ds;
    eval_cheb_basis(r2,R(1/cfg.rc2),inv2,cfg.basis_r2,R(cfg.warp2),phi,dphi,cfg.cutoff_order);
    const int pair=cfg.off.G_pair2+12*g1_sym_pair(zi,zj,cfg.S);
    const R* theta=p+cfg.off.theta_tm;
    const R* weights=p+cfg.off.W_basis2;
    #pragma unroll
    for (int c=0;c<12;++c) {
        T raw(0),dr(0);
        #pragma unroll
        for (int k=0;k<G1_NB;++k) {
            raw+=weights[c*G1_NB+k]*phi[k];
            if constexpr (Reverse && primal) dr+=weights[c*G1_NB+k]*dphi[k];
        }
        f[c]=p[pair+c]*raw;
        if constexpr (Reverse) slope[c]=primal?p[pair+c]*dr:raw;
    }
    bool chem=cfg.message_pass>=7;
    T* m=tape+(Attention?42:chem?38:36)*i;
    T weight(0);
    if (chem) {
        weight=bank_shell(r2,inv2,ds);
        if constexpr (!Reverse) { atomic_add_num(m+36,weight); if (zi==zj) atomic_add_num(m+37,weight); }
    }
    if constexpr (!Reverse) {
        T a[Attention?42:BANK_MOMENTS]={};bank_add<Attention>(x+16*j,y,f,theta,weight,a);
        #pragma unroll
        for (int k=0;k<BANK_MOMENTS;++k) atomic_add_num(m+k,a[k]);
        if constexpr (Attention) {
            #pragma unroll
            for (int k=38;k<42;++k) atomic_add_num(m+k,a[k]);
        }
    } else {
        T adj[14]={},hf[12],hy[9]={};
        T hs(0);
        bank_pull<true,Attention>(x+16*j,y,f,theta,m,weight,adj,hf,hy,hs,gp?gp+cfg.off.theta_tm:nullptr);
        #pragma unroll
        for (int k=0;k<14;++k) atomic_add_num(hx+16*j+k,adj[k]);
        if constexpr (primal) {
            R radial=0,g[3];
            #pragma unroll
            for (int c=0;c<12;++c) radial+=hf[c]*slope[c];
            if (chem) radial+=ds*(m[36]+(zi==zj?m[37]:R(0))+hs);
            bank_geometry(y,hy,inv,d,radial,g);
            #pragma unroll
            for (int k=0;k<3;++k) {
                atomic_add_real(force+3*i+k,g[k]);atomic_add_real(force+3*j+k,-g[k]);
                atomic_add_real(virial+6*b+k,g[k]*d[k]);
            }
            atomic_add_real(virial+6*b+3,g[0]*d[1]);
            atomic_add_real(virial+6*b+4,g[0]*d[2]);
            atomic_add_real(virial+6*b+5,g[1]*d[2]);
        } else {
            bool full=__activemask()==0xffffffffu;
#ifdef LOUPF_F64
            if constexpr (std::is_same_v<R,float>) {
                if (!(threadIdx.x&31)) atomicOr(&d_gradcheck_edge_paths,full?128u:256u);
            }
#endif
            #pragma unroll 1
            for (int c=0;c<12;++c) {
                atomic_add_pgrad(gp+pair+c,hf[c]*slope[c]);
                R row[G1_NB];
                #pragma unroll
                for (int k=0;k<G1_NB;++k) row[k]=(hf[c]*p[pair+c]*phi[k]).d;
                add_shared_gradient(full,gp+cfg.off.W_basis2+c*G1_NB,row);
            }
        }
    }
}

template<bool Reverse,bool Attention,class T,class R>
__global__ void k_bank_sites(int n,bool chem,const int* sp,const int* frame,const R* theta,const R* cond,
        const T* x,const T* w,T* tape,const T* he,T* energy,T* hx,T* hw,R* gt,R* gc) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    int b=frame[i];
    auto eval=[&](auto conditioned) {
        constexpr bool C=decltype(conditioned)::value;
        return bank_site<Reverse,C,Attention,T,R>(theta,C?cond+12*sp[i]:nullptr,x+16*i,w[i],tape+(Attention?42:C?38:36)*i,
            Reverse?he[b]:T(0),Reverse?hx+16*i:nullptr,Reverse?hw+i:nullptr,gt,gc?gc+12*sp[i]:nullptr);
    };
    T e=(Attention || chem)?eval(std::true_type{}):eval(std::false_type{});
    if (energy) atomic_add_num(energy+b,e);
}

template<bool Reverse,class T,class R>
void run_bank(const LoupFConfig& c,const DevBatch<R>& b,const R* p,const R* tangent,const R* strain,
        const T* x,const T* w,T* tape,const T* he,T* energy,T* hx,T* hw,R* force,R* virial,R* gp) {
    bool chem=c.message_pass>=7;
    LFG1_CUDA_CHECK(cudaMemsetAsync(tape,0,sizeof(T)*size_t(b.N)*(c.message_pass==8?42:chem?38:36)));
    auto pass=[&](auto attention) {
        constexpr bool A=decltype(attention)::value;
        auto edges=[&](auto reverse) {
            k_bank_edges<decltype(reverse)::value,A,T,R><<<(b.E2+127)/128,128>>>(c,b.E2,b.e2_i,b.e2_j,b.e2_fr,
                b.e2_d,b.atom_sp,p,tangent,strain,x,tape,hx,force,virial,gp);
        };
        edges(std::false_type{});
        k_bank_sites<Reverse,A,T,R><<<(b.N+127)/128,128>>>(b.N,chem,b.atom_sp,b.atom_fr,p+c.off.theta_tm,
            chem?p+c.message_offset():nullptr,x,w,tape,he,energy,hx,hw,gp?gp+c.off.theta_tm:nullptr,
            gp && chem?gp+c.message_offset():nullptr);
        if constexpr (Reverse) edges(std::true_type{});
    };
    if (c.message_pass==8) pass(std::true_type{});
    else pass(std::false_type{});
}
