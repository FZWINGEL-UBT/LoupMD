#pragma once
// Inside namespace md. Displacements are sender minus receiver. The
// opposite directed edge gives the incoming force and the sender pullback;
// only the outgoing edge contributes to the directed strain sum.
template<bool Back>
__global__ void k_site_joint_md(int n,const int* row,const uint32_t* col,Geometry g,
        site_joint::State<float>* state,double* F,double* W) {
    constexpr int K=site_joint::K;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(i>=n)return;
    float r[K]={},s[K]={},den=0,force[3]={},w[6]={};
    auto& a=state[i];
    for(int e=row[i]+lane;e<row[i+1];e+=32) {
        float4 v=g.vec[e];
        float u[3]={v.x*g.inv_rc,v.y*g.inv_rc,v.z*g.inv_rc};
        float t=1-(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
        if(t<=0)continue;
        auto& b=state[col[e]];
        if constexpr (Back) {
            float unused[K]={};
            float out=site_joint::edge<true>(t,a,b,r,unused);
            float in=site_joint::edge<true>(t,b,a,unused,s);
            for(int k=0;k<3;++k){force[k]+=(out+in)*u[k];w[k]+=out*u[k]*u[k];}
            w[3]+=out*u[0]*u[1];w[4]+=out*u[0]*u[2];w[5]+=out*u[1]*u[2];
        } else {
            site_joint::edge<false>(t,a,b,r,s);
            den+=t*t*t;
        }
    }
    for(float& x:r)x=subwarp_sum(x,0xffffffff,32);
    if constexpr (Back) {
        for(float& x:s)x=subwarp_sum(x,0xffffffff,32);
        for(float& x:force)x=subwarp_sum(x,0xffffffff,32);
        for(float& x:w)x=subwarp_sum(x,0xffffffff,32);
        if(!lane) {
            for(int k=0;k<K;++k){a.dz[k]=r[k];a.dz[k+K]=s[k];}
            for(int k=0;k<3;++k)F[3*i+k]+=double(force[k]*g.inv_rc);
            for(int k=0;k<6;++k)atomicAdd(W+k,double(w[k]));
        }
    } else {
        den=subwarp_sum(den,0xffffffff,32);
        if(!lane) {
            for(int k=0;k<K;++k)a.num[k]=r[k];
            a.den=den;
        }
    }
}
