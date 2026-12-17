#pragma once
// Full directed CSR. Each warp owns one atom: gather first, then gather
// both displacement derivatives and only the sender pullback for this atom.
template<bool Reverse,bool Chem,bool Attention>
__global__ void radial_gather(int n,Geometry geo,const int* row,const uint32_t* col,
        const float* theta,const float* x,float* tape,float* hx,float4* force,double* W) {
    constexpr int M=Attention?42:Chem?38:36;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if (i>=n) return;
    float accum[Reverse?14:M]={},F[3]={},vir[6]={};
    const int zi=geo.species[i];
    for (int e=row[i]+lane;e<row[i+1];e+=32) {
        float4 v=geo.vec[e];
        float d[3]={v.x,v.y,v.z};
        float r2=v.x*v.x+v.y*v.y+v.z*v.z;
        if (r2<=1e-12f || r2*geo.inv_rc2>=1.f) continue;
        int j=col[e],zj=geo.species[j];
        float inv=rsqrtf(r2),y[9]={1.f,v.x*inv,v.y*inv,v.z*inv};
        eval_sh2_num(y[1],y[2],y[3],y+4);
        float f[12],df[12],ds=0,weight=0;
        geo.radial<12>(zi,zj,r2,f,df);
        if constexpr (Chem) {
            weight=bank_shell(r2,geo.inv_rc2,ds);
            if constexpr (!Reverse) { accum[36]+=weight; if (zi==zj) accum[37]+=weight; }
        }
        if constexpr (!Reverse) {
            bank_add<Attention>(x+16*j,y,f,theta,weight,accum);
        } else {
            // Opposite orientations use the same symmetric radial values;
            // vector components change sign, quadrupole components do not.
            #pragma unroll
            for (int side=0;side<2;++side) {
                const float* h=tape+M*(side?j:i);
                float hy[9]={},hf[12],g[3],radial=0,hs=0;
                if (!side) bank_pull<false,Attention,float,float>(x+16*j,y,f,theta,h,weight,nullptr,hf,hy,hs,nullptr);
                else bank_pull<true,Attention,float,float>(x+16*i,y,f,theta,h,weight,accum,hf,hy,hs,nullptr);
                #pragma unroll
                for (int k=0;k<12;++k) radial+=df[k]*hf[k];
                if constexpr (Chem) radial+=ds*(h[36]+(zi==zj?h[37]:0.f)+hs);
                bank_geometry(y,hy,inv,d,radial,g);
                if (!side) {
                    vir[0]+=g[0]*d[0]; vir[1]+=g[1]*d[1]; vir[2]+=g[2]*d[2];
                    vir[3]+=g[0]*d[1]; vir[4]+=g[0]*d[2]; vir[5]+=g[1]*d[2];
                }
                #pragma unroll
                for (int k=0;k<3;++k) { F[k]+=side?-g[k]:g[k];d[k]=-d[k];y[k+1]=-y[k+1]; }
            }
        }
    }
    #pragma unroll
    for (int k=0;k<(Reverse?14:M);++k) {
        float a=message_sum(accum[k]);
        if (!lane) {
            if constexpr (Reverse) hx[16*i+k]+=a;
            else tape[M*i+k]=a;
        }
    }
    if constexpr (Reverse) {
        #pragma unroll
        for (int k=0;k<3;++k) F[k]=message_sum(F[k]);
        if (!lane) force[i]=make_float4(F[0],F[1],F[2],0.f);
        #pragma unroll
        for (int k=0;k<6;++k) {
            float a=message_sum(vir[k]);
            if (!lane) atomicAdd(W+k,double(a));
        }
    }
}

template<bool Chem,bool Attention>
__global__ void radial_sites(int n,const int* sp,const float* theta,const float* cond,
        const float* x,const float* w,float* tape,float* energy,float* hx,float* hw) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float grad[14]={};
    energy[i]=bank_site<true,Chem,Attention,float,float>(theta,Chem?cond+12*sp[i]:nullptr,x+16*i,w[i],
                        tape+(Attention?42:Chem?38:36)*i,1.f,grad,hw+i,nullptr,nullptr);
    #pragma unroll
    for (int k=0;k<16;++k) hx[16*i+k]=k<14?grad[k]:0.f;
}
