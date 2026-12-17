#pragma once
// Included in namespace md after Geometry. Full directed CSR gives both terms
// of the displacement derivative without scattering to a neighbor or storing
// an edge tape. Only the six virial components need a global reduction.
__device__ __forceinline__ float message_sum(float x) {
    #pragma unroll
    for (int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}

// Tensor transport runs before the reciprocal energy; its pullback runs
// after it. Use the same two directed CSR gathers as the scalar/vector pass.
template<bool Reverse, bool Tensor=false, bool Field=false>
__global__ void message_gather(int n, int mode, Geometry geo, const int* row, const uint32_t* col,
        const int* sp, const float* p, const float* x, const float* w, float* tape,
        float* energy, float* hx, float* hw, float4* force, double* W) {
    constexpr int M=Tensor ? 14 : 8;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if (i>=n) return;
    float accum[M]={}, F[3]={}, vir[6]={};
    const int zi=geo.species[i];
    for (int e=row[i]+lane;e<row[i+1];e+=32) {
        float4 vec=geo.vec[e];
        float d[3]={vec.x,vec.y,vec.z};
        float r2=vec.x*vec.x+vec.y*vec.y+vec.z*vec.z;
        if (r2<=1e-12f || r2*geo.inv_rc2>=1.f) continue;
        int j=col[e];
        float f[4],df[4];
        geo.radial<4>(zi,geo.species[j],r2,f,df);
        float inv=message_direction(mode,r2,geo.inv_rc);
        float u[3]={d[0]*inv,d[1]*inv,d[2]*inv};
        if constexpr (!Reverse) {
            message_add<Tensor>(x+16*j,u,f,accum);
        } else {
            float hu[3]={},hf[4],g[3];
            message_pull<Tensor,false,float>(x+16*j,u,f,tape+M*i,nullptr,hf,hu);
            message_geometry_grad(message_unit(mode),inv,d,u,df,hf,hu,g);
            // Sum dE_i/d(strain) once. The j row will contribute dE_j.
            vir[0]+=g[0]*d[0]; vir[1]+=g[1]*d[1]; vir[2]+=g[2]*d[2];
            vir[3]+=g[0]*d[1]; vir[4]+=g[0]*d[2]; vir[5]+=g[1]*d[2];
            float rev[3]={-u[0],-u[1],-u[2]}, hur[3]={},gr[3];
            message_pull<Tensor,true>(x+16*i,rev,f,tape+M*j,accum,hf,hur);
            // For E_j the displacement is -d, hence add its radial term
            // and subtract its projected direction derivative.
            float dr[3]={-d[0],-d[1],-d[2]};
            message_geometry_grad(message_unit(mode),inv,dr,rev,df,hf,hur,gr);
            #pragma unroll
            for (int a=0;a<3;++a) F[a]+=g[a]-gr[a];
        }
    }
    #pragma unroll
    for (int a=0;a<M;++a) accum[a]=message_sum(accum[a]);
    if constexpr (!Reverse) {
        if constexpr (Tensor) {
            if (!lane) {
                if constexpr (!Field) {
                    if (mode==5)
                        tensor_mix<false,float>(p+8*sp[i],x+16*i,accum,tape+16*n+16*i,nullptr,nullptr);
                }
                #pragma unroll
                for (int a=0;a<M;++a) tape[M*i+a]=accum[a];
            }
        } else if (!lane) {
            energy[i]+=message_site<true>(mode,p+8*sp[i],x+16*i,w[i],accum,1.f,hx+16*i,hw+i,nullptr);
            #pragma unroll
            for (int a=0;a<8;++a) tape[8*i+a]=accum[a];
        }
    } else {
        #pragma unroll
        for (int a=0;a<3;++a) F[a]=message_sum(F[a]);
        #pragma unroll
        for (int a=0;a<6;++a) vir[a]=message_sum(vir[a]);
        if (!lane) {
            float4 v=Field ? float4{} : force[i];
            force[i]=make_float4(v.x+F[0],v.y+F[1],v.z+F[2],v.w);
            #pragma unroll
            for (int k=0;k<M;++k) hx[16*i+packet_slot(k)]+=accum[k];
            #pragma unroll
            for (int a=0;a<6;++a) atomicAdd(W+a,double(vir[a]));
        }
    }
}
