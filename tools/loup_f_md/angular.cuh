#pragma once
// One warp owns a site and rank. The reversed image has u_ji=-u_ij;
// it supplies the incoming force and sender adjoint, but not a second
// strain contribution. All fields are fixed-size per-site records.
template<bool Back>
__global__ void k_angular_md(int n,const int* row,const uint32_t* col,Geometry g,
        const float* filters,angular::State<float>* state,double* F,double* W) {
    constexpr int K=angular::K;
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32,i=id/K,rank=id%K,lane=threadIdx.x&31;
    if(i>=n)return;
    const float* p=filters+8*rank;
    auto& a=state[id];
    float r[8]{},s[8]{},den=0,force[3]{},w[6]{};
    for(int e=row[i]+lane;e<row[i+1];e+=32) {
        float4 v=g.vec[e];
        float u[3]={g.inv_rc*v.x,g.inv_rc*v.y,g.inv_rc*v.z};
        float t=1-(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
        if(t<=0)continue;
        auto& b=state[col[e]*K+rank];
        float du[3];
        angular::edge<Back,true,false,float,float>(a,b,p,u,t,r,nullptr,du,nullptr);
        if constexpr (Back) {
            float minus[3]={-u[0],-u[1],-u[2]},dv[3];
            angular::edge<true,false,true,float,float>(b,a,p,minus,t,nullptr,s,dv,nullptr);
            for(int k=0;k<3;++k){force[k]+=du[k]-dv[k];w[k]+=du[k]*u[k];}
            w[3]+=du[0]*u[1];w[4]+=du[0]*u[2];w[5]+=du[1]*u[2];
        } else den+=t*t*t;
    }
    for(float& x:r)x=subwarp_sum(x,0xffffffff,32);
    if constexpr (Back) {
        for(float& x:s)x=subwarp_sum(x,0xffffffff,32);
        for(float& x:force)x=subwarp_sum(x,0xffffffff,32);
        for(float& x:w)x=subwarp_sum(x,0xffffffff,32);
        if(!lane) {
            for(int k=0;k<8;++k){a.bar[0][k]=r[k];a.bar[1][k]=s[k];}
            // Two ranks contribute to this receiver. Neither writes the
            // neighbor force; all additions use the FP64 force owner.
            for(int k=0;k<3;++k)atomicAdd(F+3*i+k,double(force[k]*g.inv_rc));
            for(int k=0;k<6;++k)atomicAdd(W+k,double(w[k]));
        }
    } else {
        den=subwarp_sum(den,0xffffffff,32);
        if(!lane) {
            for(int k=0;k<8;++k)a.m[k]=r[k];
            a.norm=den;
        }
    }
}

template<bool Back>
inline void angular_md(const LoupFConfig& c,int n,const int* row,const uint32_t* col,Geometry g,
        const int* species,const float* weights,angular::State<float>* states,double* F,double* W,
        cudaStream_t stream) {
    if(!c.angular_transport)return;
    const int count=n*angular::K,blocks=(count+127)/128;
    const float* p=weights+c.angular_offset(0);
    if constexpr (Back)
        angular::feedback<true,float,float><<<blocks,128,0,stream>>>(n,species,p,g.env,g.grad,states,nullptr);
    else
        angular::project<false,float,float><<<blocks,128,0,stream>>>(n,species,p,g.env,g.grad,states,nullptr);
    k_angular_md<Back><<<(count+3)/4,128,0,stream>>>(n,row,col,g,weights+c.angular_offset(c.S),states,F,W);
    if constexpr (Back)
        angular::project<true,float,float><<<blocks,128,0,stream>>>(n,species,p,g.env,g.grad,states,nullptr);
    else
        angular::feedback<false,float,float><<<blocks,128,0,stream>>>(n,species,p,g.env,g.grad,states,nullptr);
}
