#pragma once
// V26, inside namespace md. One warp per receiver, reusing the cell-image
// displacements. The reverse row owns BOTH directed force contributions,
// but the strain sum uses only the forward edge, counted once.
template<bool Back,bool Polar>
__global__ void k_relay_md(int n,const int* row,const uint32_t* col,Geometry g,
        const int* species,const float* weights,double* F,double* W){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(i>=n)return;
    using Filter=RelayFilter<Polar,float>;
    constexpr int pitch=3*Filter::count;
    const float* p=weights+pitch*species[i];
    RelayField<float> sum,a,b,ai,bi;
    if constexpr(Back){
        ai.load<Polar,false>(g.env+size_t(i)*EdgeS1D::M1);
        bi.load<Polar,true>(g.grad+size_t(i)*EdgeS1D::M1);
    }
    float force[3]={},w[6]={};
    for(int e=row[i]+lane;e<row[i+1];e+=32){
        float4 v=g.vec[e];
        float u[3]={g.inv_rc*v.x,g.inv_rc*v.y,g.inv_rc*v.z};
        float s=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
        if(s>=1)continue;
        int j=col[e];
        Filter f;f.template eval<Back>(s,p);
        a.load<Polar,false>(g.env+size_t(j)*EdgeS1D::M1);
        if constexpr(Back){
            float du[3],dv[3],minus[3]={-u[0],-u[1],-u[2]};
            f.reverse(u,a,bi,du,nullptr);
            b.load<Polar,true>(g.grad+size_t(j)*EdgeS1D::M1);
            f.template eval<true>(s,weights+pitch*species[j]);
            f.template add<true>(minus,b,sum);
            f.reverse(minus,ai,b,dv,nullptr);
            for(int k=0;k<3;++k){force[k]+=du[k]-dv[k];w[k]+=du[k]*u[k];}
            w[3]+=du[0]*u[1];w[4]+=du[0]*u[2];w[5]+=du[1]*u[2];
        }else f.template add<false>(u,a,sum);
    }
    for(int d=16;d;d/=2){
        sum.q+=__shfl_down_sync(0xffffffff,sum.q,d);
        if constexpr(Polar)for(float& x:sum.v)x+=__shfl_down_sync(0xffffffff,x,d);
        if constexpr(Back){
            for(float& x:force)x+=__shfl_down_sync(0xffffffff,x,d);
            for(float& x:w)x+=__shfl_down_sync(0xffffffff,x,d);
        }
    }
    if(!lane){
        float* dst=(Back?g.grad:g.env)+size_t(i)*EdgeS1D::M1;
        dst[Back?0:EdgeS1D::R0-1]+=sum.q;
        if constexpr(Polar)for(int k=0;k<3;++k)dst[EdgeS1D::OFF1+(Back?0:3*(EdgeS1D::R1-1))+k]+=sum.v[k];
        if constexpr(Back){
            for(int k=0;k<3;++k)F[3*i+k]+=double(force[k]*g.inv_rc);
            for(int k=0;k<6;++k)atomicAdd(W+k,double(w[k]));
        }
    }
}
