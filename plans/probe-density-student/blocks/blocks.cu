#include "loupt_ws.cuh"
#include <array>
#include <stdexcept>

namespace experiment {
using namespace loupt::ws;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> std::vector<T> host(const T *p, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template<class T> T *alloc(size_t n) {
    T *p; check(cudaMalloc(&p, n*sizeof(T))); return p;
}
template<class T> T *device(const std::vector<T>& v) {
    T *p=alloc<T>(v.size()); check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); return p;
}

// Each role is contiguous. Input and output of the gather use the native sorted layout.
__global__ void pack(int nm, const int *index, const float4 *pos, const uint4 *send, float4 *mp, uint4 *mq) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<3*nm) { int j=index[i]; mp[i]=pos[j]; mq[i]=send[j]; }
}
struct Acc {
    float s=0,t=0,x=0,y=0,z=0;
};
template<int group,int stride=0,bool directed=false>
__global__ void gather(int nm,int np,const int *__restrict__ index,const int *__restrict__ row,
                       const uint32_t *__restrict__ entries,const float4 *__restrict__ pos,
                       const uint4 *__restrict__ features,WsWeights W,float4 *__restrict__ out) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x, mol=tid/group, lane=tid%group;
    if(mol>=nm) return;
    float4 receiver[3];
    Acc a[3];
    #pragma unroll
    for(int r=0;r<3;++r) receiver[r]=__ldg(pos+r*nm+mol);
    const int begin=stride?mol*stride:row[mol], end=stride?(begin+row[mol]):row[mol+1];
    for(int k=begin+lane;k<end;k+=group) {
        uint32_t e=__ldg(entries+k);
        int donor=e>>14, shift=(e>>9)&31, mask=e&511;
        float4 sh=__ldg(W.sh+shift);
        #pragma unroll
        for(int s=0;s<3;++s) {
            if(!(mask&(0x49<<s))) continue;
            float4 pj=__ldg(pos+s*nm+donor);
            uint4 sq=__ldg(features+s*nm+donor);
            float q0,q1,px,py,pz,unused;
            unp_h2(sq.x,q0,q1); unp_h2(sq.z,px,unused); unp_h2(sq.w,py,unused); unp_h2(sq.y,pz,unused);
            #pragma unroll
            for(int r=0;r<3;++r) {
                if(!(mask&(1<<(3*r+s)))) continue;
                float vx=receiver[r].x-pj.x+sh.x,vy=receiver[r].y-pj.y+sh.y,vz=receiver[r].z-pj.z+sh.z;
                float d2=vx*vx+vy*vy+vz*vz;
                if(d2>=W.b2r_rc2) continue;
                float t=d2*W.b2r_idu;
                int idx=min(static_cast<int>(t),127);
                float f=t-idx;
                // Native species are H=0, O=1. The directed table indexes receiver first.
                idx+=128*(directed ? (2*(r==0)+(s==0)) : ((s==0)+(r==0)));
                float2 f01=ws_sp2_val(__ldg(W.b2rtab16_01+idx),f);
                float2 f23=ws_sp2_val(__ldg(W.b2rtab16_23+idx),f);
                float fd2=ws_sp1_val(__ldg(W.b2rtab16_u2+idx),f);
                float bv=px*vx+py*vy+pz*vz;
                float cu=fmaf(fd2,bv,-f23.x*q0);
                a[r].s=fmaf(f23.x,bv,fmaf(f01.x,q0,a[r].s));
                a[r].t=fmaf(f01.y,q1,a[r].t);
                a[r].x=fmaf(cu,vx,fmaf(f23.y,px,a[r].x));
                a[r].y=fmaf(cu,vy,fmaf(f23.y,py,a[r].y));
                a[r].z=fmaf(cu,vz,fmaf(f23.y,pz,a[r].z));
            }
        }
    }
    unsigned active=__activemask();
    #pragma unroll
    for(int r=0;r<3;++r) {
        for(int d=group/2;d;d/=2) {
            a[r].s+=__shfl_down_sync(active,a[r].s,d,group);
            a[r].t+=__shfl_down_sync(active,a[r].t,d,group);
            a[r].x+=__shfl_down_sync(active,a[r].x,d,group);
            a[r].y+=__shfl_down_sync(active,a[r].y,d,group);
            a[r].z+=__shfl_down_sync(active,a[r].z,d,group);
        }
        if(lane==0) {
            int i=index[r*nm+mol];
            out[i]=make_float4(a[r].s,a[r].t,a[r].x,a[r].y);
            reinterpret_cast<float*>(out+np)[i]=a[r].z;
        }
    }
}

void run(const WsLaunchCtx& x) {
    check(cudaStreamSynchronize(x.st));
    auto perm=host(x.perm,x.Np),row=host(x.b2p_row,x.Np+1);
    auto edges=host(x.b2p_il,row.back());
    auto positions=host(x.W.pos_s,x.Np);
    int n=*std::max_element(perm.begin(),perm.end())+1, nm=n/3;
    if (n%3 || nm>=(1<<18) || x.W.b2r_sp!=1) throw std::runtime_error("unsupported water shape");
    std::vector<int> index(n,-1);
    for(int i=0;i<x.Np;++i) if(perm[i]>=0) {
        int role=perm[i]%3; unsigned sp; memcpy(&sp,&positions[i].w,sizeof(sp));
        if(sp!=unsigned(role==0)) throw std::runtime_error("input atom order must be repeating O,H,H");
        index[role*nm+perm[i]/3]=i;
    }
    if(std::find(index.begin(),index.end(),-1)!=index.end()) throw std::runtime_error("missing molecule member");
    std::vector<int> rows(nm+1);
    std::vector<uint32_t> entries;
    std::vector<uint32_t> keys;
    int count=0;
    for(int m=0;m<nm;++m) {
        keys.clear();
        for(int r=0;r<3;++r) {
            int i=index[r*nm+m];
            for(int e=row[i];e<row[i+1];++e) {
                uint32_t de=edges[e]; int j=perm[de>>5];
                keys.push_back((uint32_t(j/3)<<14)|((de&31)<<9)|(1u<<(3*r+j%3)));
            }
        }
        std::sort(keys.begin(),keys.end());
        uint32_t prev=0, mask=0;
        for(auto key:keys) {
            if((key>>9)!=prev) {
                if(mask) entries.push_back((prev<<9)|mask);
                prev=key>>9; mask=0;
            }
            if(mask&key&511) throw std::runtime_error("duplicate edge within molecule tile");
            mask|=key&511; ++count;
        }
        if(mask) entries.push_back((prev<<9)|mask);
        rows[m+1]=entries.size();
    }
    if(count!=row.back()) throw std::runtime_error("edge count mismatch");
    int *idx=device(index), *br=device(rows); uint32_t *be=device(entries);
    float4 *mp=alloc<float4>(n); uint4 *mq=alloc<uint4>(n);
    float4 *reference=alloc<float4>(2*x.Np), *out=alloc<float4>(2*x.Np);
    auto pack_now=[&](){pack<<<(n+255)/256,256,0,x.st>>>(nm,idx,x.W.pos_s,x.send_q,mp,mq);};
    auto stock=[&](){k_ws_b2r_gather_f16<2,1,128,true,0,2,false,0><<<x.b32,256,0,x.st>>>(
        x.Np,x.blkz,x.perm,x.b2p_row,x.b2p_il,x.W.pos_s,x.W.sh,x.send_q,x.send_vz,x.W.b2r_sendQ,x.W,reference);};
    auto blocks=[&](auto gr) {constexpr int g=decltype(gr)::value;
        gather<g><<<(nm*g+127)/128,128,0,x.st>>>(nm,x.Np,idx,br,be,mp,mq,x.W,out);};
    auto test=[&](auto gr){
        pack_now(); stock(); blocks(gr); check(cudaStreamSynchronize(x.st));
        auto expected=host((float*)reference,5ull*x.Np), actual=host((float*)out,5ull*x.Np);
        std::array<double,5> mx{},sq{},ref{};
        for(auto i:index) for(int c=0;c<5;++c) {
            int k=c<4?4*i+c:4*x.Np+i;
            double v=expected[k], err=actual[k]-v; if(!std::isfinite(err)) throw std::runtime_error("nonfinite channel");
            mx[c]=std::max(mx[c],std::abs(err)); sq[c]+=err*err; ref[c]+=v*v;
        }
        for(int c=0;c<5;++c) {
            double rms=std::sqrt(sq[c]/n), rel=std::sqrt(sq[c]/std::max(ref[c],1.e-50));
            printf("PARITY atoms=%d group=%d component=%d max=%.9g rms=%.9g relative=%.9g\n",n,gr.value,c,mx[c],rms,rel);
            if(rel>1.e-5) throw std::runtime_error("channel parity gate");
        }
    };
    auto four=std::integral_constant<int,4>{}; auto eight=std::integral_constant<int,8>{}; auto sixteen=std::integral_constant<int,16>{};
    printf("LAYOUT atoms=%d padded=%d molecules=%d edges=%d tiles=%zu edges_per_tile=%.4f\n",n,x.Np,nm,count,entries.size(),double(count)/entries.size());
    test(four); test(eight); test(sixteen);
    cudaEvent_t start,stop; check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    auto time=[&](const char* label,auto fn,int rep){
        int it=std::max(8,std::min(400,2000000/n));
        for(int i=0;i<3;++i) fn();
        check(cudaEventRecord(start,x.st)); for(int i=0;i<it;++i) fn();
        check(cudaEventRecord(stop,x.st)); check(cudaEventSynchronize(stop)); float ms;
        check(cudaEventElapsedTime(&ms,start,stop));
        printf("TIME atoms=%d rep=%d kernel=%s iterations=%d ns_atom=%.7f\n",n,rep,label,it,ms*1e6/(it*double(n)));
    };
    for(int rep=0;rep<4;++rep){
        if(!(rep&1)) time("stock",stock,rep);
        time("pack",pack_now,rep);
        auto variant=[&](const char *name,auto group){ time(name,[&](){pack_now();blocks(group);},rep); };
        if(!(rep&1)){variant("pack_block4",four);variant("pack_block8",eight);variant("pack_block16",sixteen);}
        else {variant("pack_block16",sixteen);variant("pack_block8",eight);variant("pack_block4",four);}
        if(rep&1) time("stock",stock,rep);
    }
    fflush(stdout);
    std::exit(0); // isolated replay has no need to run the subsequent atom, backward or MD kernels
}
}

#ifndef MOLECULE_BLOCK_MD
extern "C" void actual(const loupt::ws::WsLaunchCtx&) asm("__real__ZN5loupt2ws16ws_launch_l2_fwdERKNS0_11WsLaunchCtxE");
extern "C" void wrap(const loupt::ws::WsLaunchCtx&) asm("__wrap__ZN5loupt2ws16ws_launch_l2_fwdERKNS0_11WsLaunchCtxE");
extern "C" void wrap(const loupt::ws::WsLaunchCtx& x) {
    if(x.b2r && x.S==2 && x.Cm==2 && x.Cv==1 && !x.Cq && !x.b2r_efg && x.W.b2r_sp==1) experiment::run(x);
    actual(x);
}
#endif
