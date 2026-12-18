#pragma once
// V44: independent high-order ACE features into the full V42 input, before
// joint messages. No extra edges. See Drautz, Phys. Rev. B 99, 014104 (2019).
// Included in loup_f_g1 after the rank contractions and site tape.
namespace ace {
constexpr int channels=K*features, outputs=site_joint::D, tile=16;
static_assert(K==LoupFConfig::ace_ranks && width==LoupFConfig::ace_width &&
              channels==LoupFConfig::ace_features && outputs==80);

// A CTA computes 16 sites x 16 outputs. Coalesced W loads in either
// direction; transpose in shared memory on the return trip. When Back,
// site_joint::project has replaced the consumed site input with its
// pre-standardization-pullback adjoint. The feature buffer becomes dphi.
template<bool Back,class T,class Tape,class R>
__global__ void mix(int n,const R* W,Tape* tape,T* phi) {
    constexpr int inner=Back ? outputs : channels;
    int x=threadIdx.x,y=threadIdx.y,i=tile*blockIdx.x+y,j=tile*blockIdx.y;
    __shared__ R raw[tile*tile*sizeof(T)/sizeof(R)],weights[tile][tile+1];
    T* a=reinterpret_cast<T*>(raw);
    T sum(0);
    #pragma unroll 1
    for(int k=0;k<inner;k+=tile) {
        T v(0);
        if(i<n) {
            if constexpr(Back) v=tape[i].in[k+x];
            else v=phi[size_t(i)*channels+k+x];
        }
        a[y*tile+x]=v;
        if constexpr(Back) weights[x][y]=W[(j+y)*outputs+k+x];
        else weights[y][x]=W[(k+y)*outputs+j+x];
        __syncthreads();
        #pragma unroll
        for(int p=0;p<tile;++p)sum+=a[y*tile+p]*weights[p][x];
        __syncthreads();
    }
    if(i<n) {
        if constexpr(Back) phi[size_t(i)*channels+j+x]=sum;
        else tape[i].in[j+x]+=sum;
    }
}

// The parameter adjoint is the tangent of phi^T dX. Reduce across
// 128 sites per tile before touching the one shared SOAP matrix.
template<class R,class Tape>
__global__ void mix_gradient(int n,const Dual<R>* phi,const Tape* tape,R* grad) {
    int x=threadIdx.x,y=threadIdx.y,j=tile*blockIdx.x,k=tile*blockIdx.y;
    __shared__ R a[tile][2*tile+1],b[tile][2*tile];
    R sum(0);
    int first=128*blockIdx.z;
    for(int i=first;i<first+128 && i<n;i+=tile) {
        Dual<R> f(0),d(0);
        if(i+y<n) {
            f=phi[size_t(i+y)*channels+k+x];
            d=tape[i+y].in[j+x];
        }
        a[y][x]=f.v;a[y][tile+x]=f.d;
        b[y][x]=d.d;b[y][tile+x]=d.v;
        __syncthreads();
        #pragma unroll
        for(int p=0;p<tile;++p)sum+=a[p][y]*b[p][x]+a[p][tile+y]*b[p][tile+x];
        __syncthreads();
    }
    atomic_add_real(grad+(k+y)*outputs+j+x,sum);
}

template<bool Back,class T,class Tape,class R>
inline void run(const LoupFConfig& c,int n,const int* species,const R* p,const T* G,T* dG,
                Tape* tape,T* phi,R* gp,cudaStream_t stream=nullptr) {
    if(!c.ace_backbone || !n)return;
    const int base=c.ace_offset(),w=c.ace_offset(c.S);
    constexpr int cols=Back ? channels : outputs;
    dim3 threads(tile,tile),blocks((n+tile-1)/tile,cols/tile);
    if constexpr(!Back)
        products<false,T,R>(n,species,p+base,G,nullptr,phi,nullptr,stream);
    if constexpr(Back && std::is_same_v<T,Dual<R>>) {
        if(gp)mix_gradient<<<dim3(outputs/tile,channels/tile,(n+127)/128),threads,0,stream>>>(n,phi,tape,gp+w);
    }
    mix<Back><<<blocks,threads,0,stream>>>(n,p+w,tape,phi);
    if constexpr(Back)
        products<true,T,R>(n,species,p+base,G,dG,phi,gp ? gp+base : nullptr,stream);
}
} // namespace ace
