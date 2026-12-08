#define MOLECULE_BLOCK_MD
#include "blocks.cu"

namespace loupt { namespace ws { namespace molecule_trial {
using experiment::alloc;
using experiment::check;
using experiment::device;
constexpr int stride=128;
struct State {
    int nm=0,*index=nullptr,*counts=nullptr,*stats=nullptr;
    uint32_t *entries=nullptr;
    float4 *positions=nullptr,*ref=nullptr;
    uint4 *features=nullptr;
    bool verify=false, bypass=false;
} state;

void start(const WsLaunchCtx& x,const std::vector<int>& perm,const std::vector<int>& species,bool csr2) {
    if(!getenv("LOUPT_MOL_BLOCKS") || atoi(getenv("LOUPT_MOL_BLOCKS"))!=1) return;
    int n=species.size(), nm=n/3;
    if(n%3 || nm>=(1<<18) || !csr2 || !x.b2r || x.S!=2 || x.Cm!=2 || x.Cv!=1 || x.Cq || x.b2r_efg || (x.W.b2r_sp!=1 && x.W.b2r_sp!=2))
        throw std::runtime_error("Molecule block experiment requires the Cm2 Cv1 water shape and separate second CSR");
    for(int i=0;i<n;++i) if(species[i]!=(i%3==0?8:1)) throw std::runtime_error("Expected fixed O,H,H order");
    std::vector<int> idx(n,-1);
    for(int si=0;si<x.Np;++si) if(perm[si]>=0){int i=perm[si];idx[(i%3)*nm+i/3]=si;}
    if(std::find(idx.begin(),idx.end(),-1)!=idx.end()) throw std::runtime_error("incomplete molecule permutation");
    state.nm=nm; state.index=device(idx); state.counts=alloc<int>(nm); state.entries=alloc<uint32_t>(size_t(nm)*stride);
    state.features=alloc<uint4>(n);state.positions=alloc<float4>(n);state.stats=alloc<int>(3);
    check(cudaMemset(state.stats,0,3*sizeof(int)));
    state.verify=getenv("LOUPT_MOL_VERIFY") && atoi(getenv("LOUPT_MOL_VERIFY"))==1;
    if(state.verify) state.ref=alloc<float4>(2*x.Np);
}

// Repack periodic-image-specific 3x3 masks after each change of the second neighbor graph.
__global__ void rebuild(int nm,int capacity,const int* role_index,const int* orig,const int* row,
                        const uint32_t* edges,int* counts,uint32_t* blocks,int* stats) {
    __shared__ uint32_t donor[256], bits[256];
    __shared__ int total;
    int m=blockIdx.x,t=threadIdx.x;
    donor[t]=donor[t+128]=~0u; bits[t]=bits[t+128]=0;
    if(t==0) total=0;
    __syncthreads();
    for(int r=0;r<3;++r) {
        int i=role_index[r*nm+m];
        for(int e=row[i]+t;e<min(row[i+1],capacity);e+=128) {
            uint32_t id=edges[e]; int j=orig[id>>5];
            uint32_t key=uint32_t(j/3)*32+(id&31);
            unsigned h=(key*2654435761u)>>24;
            bool done=false;
            for(int tries=0;tries<256;++tries) {
                uint32_t old=atomicCAS(donor+h,~0u,key);
                if(old==~0u || old==key) { atomicOr(bits+h,1u<<(3*r+j%3));done=true;break; }
                h=(h+1)&255u;
            }
            if(!done) asm("trap;");
        }
    }
    __syncthreads();
    for(int k=t;k<256;k+=128) {
        unsigned b=bits[k], warp=__ballot_sync(0xffffffffu,b!=0);
        unsigned offset=0,lane=t&31;
        if(lane==0) offset=atomicAdd(&total,__popc(warp));
        offset=__shfl_sync(0xffffffffu,offset,0)+__popc(warp&((1u<<lane)-1));
        if(b) {
            if(offset>=stride) asm("trap;");
            blocks[m*stride+offset]=(donor[k]<<9)|b;
        }
    }
    __syncthreads();
    if(t==0) {
        counts[m]=total;
        if(m==0) atomicAdd(stats,1);
    }
}
void refresh(const WsLaunchCtx& x,int capacity) {
    if(!state.nm) return;
    rebuild<<<state.nm,128,0,x.st>>>(state.nm,capacity,state.index,x.perm,x.b2p_row,x.b2p_il,state.counts,state.entries,state.stats);
}
__global__ void check_fields(int nm,int np,const int* index,const float4* ref,const float4* out,int* stats){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=3*nm)return;
    int i=index[p];float hi=0;
    for(int c=0;c<5;++c) {
        int off=c<4?4*i+c:4*np+i;
        float a=((const float*)ref)[off], b=((const float*)out)[off], diff=fabsf(a-b);
        if(!isfinite(diff)||diff>1.e-4f) asm("trap;");
        hi=fmaxf(hi,diff);
    }
    atomicMax(stats+1,__float_as_int(hi));
    if(p==0) atomicAdd(stats+2,1);
}
bool forward(const WsLaunchCtx& x){
    int nm=state.nm;if(!nm || state.bypass) return false;
    experiment::pack<<<(3*nm+255)/256,256,0,x.st>>>(nm,state.index,x.W.pos_s,x.send_q,state.positions,state.features);
    if(x.W.b2r_sp==2) experiment::gather<4,stride,true><<<(4*nm+127)/128,128,0,x.st>>>(nm,x.Np,state.index,state.counts,state.entries,state.positions,state.features,x.W,x.b2r_f);
    else experiment::gather<4,stride,false><<<(4*nm+127)/128,128,0,x.st>>>(nm,x.Np,state.index,state.counts,state.entries,state.positions,state.features,x.W,x.b2r_f);
    if(state.verify) {
        k_ws_b2r_gather_f16<2,1,128,true,0,2,false,0><<<x.b32,256,0,x.st>>>(x.Np,x.blkz,x.perm,x.b2p_row,x.b2p_il,
            x.W.pos_s,x.W.sh,x.send_q,x.send_vz,x.W.b2r_sendQ,x.W,state.ref);
        check_fields<<<(3*nm+255)/256,256,0,x.st>>>(nm,x.Np,state.index,state.ref,x.b2r_f,state.stats);
    }
    return true;
}
void bypass(bool on){state.bypass=on;}
void finish() {
    if(!state.nm)return;
    auto st=experiment::host(state.stats,3); float mx; memcpy(&mx,&st[1],sizeof(mx));
    printf("MOLECULE_MD indexing_rebuilds=%d verified_force_calls=%d max_gather_error=%.9g\n",st[0],st[2],mx);
    for(void* p:{(void*)state.index,(void*)state.counts,(void*)state.stats,(void*)state.entries,(void*)state.positions,
                 (void*)state.features,(void*)state.ref}) if(p)check(cudaFree(p));
    state={};
}
}}}
