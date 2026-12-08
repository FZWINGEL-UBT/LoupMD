// Isolated cubic-cell NVE benchmark for the fixed-topology water potential.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#define CK(expr) do { cudaError_t cudaStatus=(expr); if(cudaStatus!=cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(cudaStatus)); std::exit(2); } } while(0)
using V=double3;
__host__ __device__ V vec(double x,double y,double z){return make_double3(x,y,z);}
__host__ __device__ V operator+(V a,V b){return vec(a.x+b.x,a.y+b.y,a.z+b.z);}
__host__ __device__ V operator-(V a,V b){return vec(a.x-b.x,a.y-b.y,a.z-b.z);}
__host__ __device__ V operator*(double k,V a){return vec(k*a.x,k*a.y,k*a.z);}
__host__ __device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V cross(V a,V b){return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ V image(V d,double L){return vec(d.x-L*nearbyint(d.x/L),d.y-L*nearbyint(d.y/L),d.z-L*nearbyint(d.z/L));}
__device__ void deposit(float3* dst,V f){atomicAdd(&dst->x,(float)f.x);atomicAdd(&dst->y,(float)f.y);atomicAdd(&dst->z,(float)f.z);}
__device__ float sum_warp(float a){for(int n=16;n;n/=2)a+=__shfl_down_sync(~0u,a,n);return a;}
constexpr int capacity=192;
constexpr double skin=1.20,conversion=.009648533212,kb=.00008617333262;
struct Term {int n,id[6];float c;};
static_assert(sizeof(Term)==32);
__constant__ float radii[2][3]={{2.65f,3.55f,4.65f},{1.95f,2.85f,4.20f}};

__device__ void shape(int s,double& l,double& r,double& z){
    l=s==1?1.15:s>=3?-.38:0.; r=s==2?1.15:s>=3?-.38:0.; z=s==3?.68:s==4?-.68:0.;
}
__global__ void probes(int M,const V* pos,V* site,const V* oldPos,const V* oldSite,int* flag,bool check){
    int m=blockIdx.x*blockDim.x+threadIdx.x;if(m>=M)return;
    V o=pos[3*m],a=pos[3*m+1]-o,b=pos[3*m+2]-o,n=cross(a,b);
    bool rebuild=false;
    for(int s=0;s<5;s++){
        double l,r,z;shape(s,l,r,z);
        V q=o+l*a+r*b+z*n;site[5*m+s]=q;
        if(check){V dx=q-oldSite[5*m+s];rebuild|=dot(dx,dx)>=skin*skin/4 || !isfinite(dot(dx,dx));}
    }
    if(check)for(int j=0;j<3;j++){V d=pos[3*m+j]-oldPos[3*m+j];rebuild|=dot(d,d)>=skin*skin/4 || !isfinite(dot(d,d));}
    if(rebuild)atomicExch(flag,1);
}
__device__ int bin(double x,double L,int k){double f=x/L;return min(k-1,int((f-floor(f))*k));}
__device__ int binid(int x,int y,int z,int k){return ((x+k)%k*k+(y+k)%k)*k+(z+k)%k;}
__global__ void bin_atoms(int N,const V* x,double L,int k,int* head,int* next){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=N)return;
    V a=x[i];int j=binid(bin(a.x,L,k),bin(a.y,L,k),bin(a.z,L,k),k);
    next[i]=atomicExch(head+j,i);
}
__global__ void make_lists(int P,const V* site,const V* x,double L,int k,const int* head,const int* next,
                           int* count,int* list,int* bad){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=P)return;
    V q=site[i];int bx=bin(q.x,L,k),by=bin(q.y,L,k),bz=bin(q.z,L,k),used=0;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++)
        for(int j=head[binid(bx+a,by+b,bz+c,k)];j>=0;j=next[j]){
            if(j/3==i/5)continue;
            V d=image(x[j]-q,L);
            double rc=(j%3?4.20:4.65)+skin;
            if(dot(d,d)<rc*rc){if(used<capacity)list[i*capacity+used]=j;used++;}
        }
    if(used>capacity)atomicExch(bad,1);
    count[i]=min(used,capacity);
}

template<bool reverse>
__global__ void density(int P,const V* site,const V* pos,double L,const int* count,const int* list,
                        float* raw,const float* adj,float3* force){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid/32,lane=tid%32;if(i>=P)return;
    int m=i/5,s=i%5;V q=site[i];
    int base=m*33+3+6*s;
    float rho[6]={},g[6]={},fx=0,fy=0,fz=0;
    if constexpr(reverse)for(int k=0;k<6;k++)g[k]=adj[base+k];
    for(int j=lane;j<count[i];j+=32){
        int at=list[i*capacity+j],z=at%3!=0;
        V d=image(pos[at]-q,L);float rr=dot(d,d),weight=0;
        for(int k=0;k<3;k++){
            float rc=radii[z][k],ir=1.f/(rc*rc),u=fmaxf(0.f,1.f-rr*ir);
            if constexpr(reverse)weight+=6.f*ir*u*u*g[z*3+k];
            else rho[3*z+k]+=u*u*u;
        }
        if constexpr(reverse)if(weight!=0){
            V f=weight*d;deposit(force+at,f);fx-=f.x;fy-=f.y;fz-=f.z;
        }
    }
    if constexpr(reverse){
        fx=sum_warp(fx);fy=sum_warp(fy);fz=sum_warp(fz);
        if(lane==0){
            V f=vec(fx,fy,fz),o=pos[3*m],a=pos[3*m+1]-o,b=pos[3*m+2]-o;
            double l,r,z;shape(s,l,r,z);
            V fa=l*f+z*cross(b,f),fb=r*f+z*cross(f,a);
            deposit(force+3*m+1,fa);deposit(force+3*m+2,fb);deposit(force+3*m,f-fa-fb);
        }
    }else{
        for(int k=0;k<6;k++){float v=sum_warp(rho[k]);if(lane==0)raw[base+k]=v;}
    }
}

__device__ void symmetry(int j,int& a,int& b,float& wa,float& wb){
    a=b=0;wa=1.f;wb=0.f;
    if(j==0 || j==20){b=1;wa=.5f;wb=j==0?.5f:-.5f;}
    else if(j==1)a=2;
    else if(j<8)a=j+1;
    else if(j<14 || (j>=21 && j<27)){a=9+(j<14?j-8:j-21);b=a+6;wa=.5f;wb=j<14?.5f:-.5f;}
    else{a=21+(j<20?j-14:j-27);b=a+6;wa=.5f;wb=j<20?.5f:-.5f;}
}
__global__ void readout(int nt,const Term* term,const V* pos,float* raw,float* adj,float3* force,float* energy){
    int m=blockIdx.x,t=threadIdx.x;
    __shared__ float h[33],grad[33],rg[33],es[128];
    V o=pos[3*m],a=pos[3*m+1]-o,b=pos[3*m+2]-o;
    if(t==0){raw[33*m]=4*(dot(a,a)-.94);raw[33*m+1]=4*(dot(b,b)-.94);raw[33*m+2]=4*(dot(a,b)+.24);}
    __syncthreads();
    if(t<33){int i,j;float u,v;symmetry(t,i,j,u,v);h[t]=u*raw[m*33+i]+v*raw[m*33+j];grad[t]=rg[t]=0;}
    __syncthreads();
    float pe=0;
    for(int k=t;k<nt;k+=blockDim.x){
        Term p=term[k];float mult=p.c;
        for(int z=0;z<p.n;z++)mult*=h[p.id[z]];
        pe+=mult;
        for(int j=0;j<p.n;j++){
            float deriv=p.c;for(int z=0;z<p.n;z++)if(z!=j)deriv*=h[p.id[z]];
            atomicAdd(grad+p.id[j],deriv);
        }
    }
    es[t]=pe;__syncthreads();
    if(t<33){int i,j;float u,v;symmetry(t,i,j,u,v);atomicAdd(rg+i,u*grad[t]);if(v)atomicAdd(rg+j,v*grad[t]);}
    for(int d=64;d>0;d/=2){__syncthreads();if(t<d)es[t]+=es[t+d];}
    if(t==0){
        energy[m]=es[0];
        V fa=(-8*rg[0])*a+(-4*rg[2])*b,fb=(-8*rg[1])*b+(-4*rg[2])*a;
        deposit(force+3*m+1,fa);deposit(force+3*m+2,fb);deposit(force+3*m,-1.*(fa+fb));
    }
    if(t<33)adj[33*m+t]=rg[t];
}
__host__ __device__ double mass(int i){return i%3?1.008:15.999;}
template<bool drift>
__global__ void integrate(int N,V* pos,V* vel,const float3* F){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
    float3 f=F[i];V v=vel[i]+(.5*conversion/mass(i))*vec(f.x,f.y,f.z);
    vel[i]=v;if constexpr(drift)pos[i]=pos[i]+v;
}
template<class T>T* alloc(size_t n,const T* data=nullptr){
    T* p;CK(cudaMalloc(&p,sizeof(T)*n));if(data)CK(cudaMemcpy(p,data,n*sizeof(T),cudaMemcpyHostToDevice));return p;
}
template<class T>void read(std::ifstream& f,T* p,size_t n){if(!f.read((char*)p,n*sizeof(T)))throw std::runtime_error("short benchmark input");}

int main(int argc,char** argv){
    if(argc!=4){std::fprintf(stderr,"usage: probe_md input repeat steps\n");return 2;}
    std::ifstream input(argv[1],std::ios::binary);
    int nm,nt,rep=std::atoi(argv[2]),nsteps=std::atoi(argv[3]);double cell,refE;
    read(input,&nm,1);read(input,&nt,1);read(input,&cell,1);read(input,&refE,1);
    std::vector<V> base(nm*3),reference(nm*3);std::vector<Term> term(nt);
    read(input,base.data(),base.size());read(input,reference.data(),reference.size());read(input,term.data(),nt);
    std::vector<V> x,v;
    double L=cell*rep;int k=int(L/(4.65+skin));
    if(k<3 || rep<1 || nsteps<0)return 2;
    std::mt19937_64 random(20261204);std::normal_distribution<double> gauss;
    V momentum=vec(0,0,0);double masses=0.;
    for(int nx=0;nx<rep;nx++)for(int ny=0;ny<rep;ny++)for(int nz=0;nz<rep;nz++)for(int j=0;j<3*nm;j++){
        x.push_back(base[j]+cell*vec(nx,ny,nz));
        double u=gauss(random),w=gauss(random),z=gauss(random);
        V vel=sqrt(kb*300*conversion/mass(j))*vec(u,w,z);
        v.push_back(vel);momentum=momentum+mass(j)*vel;masses+=mass(j);
    }
    int N=x.size(),M=N/3,P=5*M;
    double ek=0;for(int i=0;i<N;i++){v[i]=v[i]-(1./masses)*momentum;ek+=mass(i)*dot(v[i],v[i])/(2*conversion);}
    for(V& vel:v)vel=sqrt(1.5*N*kb*300/ek)*vel;
    V *pos=alloc(N,x.data()),*vel=alloc(N,v.data()),*site=alloc<V>(P),*oldPos=alloc<V>(N),*oldSite=alloc<V>(P);
    float3* force=alloc<float3>(N);float *raw=alloc<float>(M*33),*adj=alloc<float>(M*33),*E=alloc<float>(M);
    Term* model=alloc(nt,term.data());
    int *head=alloc<int>(k*k*k),*next=alloc<int>(N),*cnt=alloc<int>(P),*list=alloc<int>(size_t(P)*capacity);
    int *flag=alloc<int>(1),*bad=alloc<int>(1);CK(cudaMemset(bad,0,sizeof(int)));
    cudaStream_t st;CK(cudaStreamCreate(&st));
    auto grid=[](int n){return (n+127)/128;};
    auto rebuild=[&](){
        CK(cudaMemsetAsync(head,-1,k*k*k*sizeof(int),st));
        bin_atoms<<<grid(N),128,0,st>>>(N,pos,L,k,head,next);
        make_lists<<<grid(P),128,0,st>>>(P,site,pos,L,k,head,next,cnt,list,bad);
        CK(cudaMemcpyAsync(oldPos,pos,N*sizeof(V),cudaMemcpyDeviceToDevice,st));
        CK(cudaMemcpyAsync(oldSite,site,P*sizeof(V),cudaMemcpyDeviceToDevice,st));
        int overflow;CK(cudaMemcpyAsync(&overflow,bad,sizeof(int),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));
        if(overflow)throw std::runtime_error("neighbor-list capacity exceeded");
    };
    auto forces=[&](){
        CK(cudaMemsetAsync(force,0,sizeof(float3)*N,st));
        density<false><<<grid(P*32),128,0,st>>>(P,site,pos,L,cnt,list,raw,adj,force);
        readout<<<M,128,0,st>>>(nt,model,pos,raw,adj,force,E);
        density<true><<<grid(P*32),128,0,st>>>(P,site,pos,L,cnt,list,raw,adj,force);
    };
    probes<<<grid(M),128,0,st>>>(M,pos,site,oldPos,oldSite,flag,false);rebuild();forces();
    CK(cudaStreamSynchronize(st));
    std::vector<float3> F(N);std::vector<float> e(M);CK(cudaMemcpy(F.data(),force,N*sizeof(float3),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(e.data(),E,M*sizeof(float),cudaMemcpyDeviceToHost));
    double ss=0,mx=0;for(int i=0;i<N;i++){
        V d=vec(F[i].x,F[i].y,F[i].z)-reference[i%(3*nm)];ss+=dot(d,d);
        mx=std::max({mx,std::abs(d.x),std::abs(d.y),std::abs(d.z)});
    }
    double ferr=1000*sqrt(ss/(3*N)),ediff=1000*(std::accumulate(e.begin(),e.end(),0.)/M-refE/nm)/3.;
    std::printf("reference force_rms_meV_A=%.8g max_meV_A=%.8g energy_difference_meV_atom=%.8g\n",ferr,1000*mx,ediff);
    if(!(ferr<.2 && mx*1000<1 && std::abs(ediff)<.05))return 3;
    if(!nsteps)return 0;
    cudaGraph_t graph;cudaGraphExec_t executable;
    CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));forces();
    integrate<false><<<grid(N),128,0,st>>>(N,pos,vel,force);
    CK(cudaStreamEndCapture(st,&graph));CK(cudaGraphInstantiate(&executable,graph,0));
    auto step=[&](){
        CK(cudaMemsetAsync(flag,0,sizeof(int),st));
        integrate<true><<<grid(N),128,0,st>>>(N,pos,vel,force);
        probes<<<grid(M),128,0,st>>>(M,pos,site,oldPos,oldSite,flag,true);
        int trigger=0;CK(cudaMemcpyAsync(&trigger,flag,4,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));
        if(trigger)rebuild();
        CK(cudaGraphLaunch(executable,st));return trigger;
    };
    auto thermo=[&](){
        CK(cudaStreamSynchronize(st));CK(cudaMemcpy(v.data(),vel,N*sizeof(V),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(e.data(),E,M*sizeof(float),cudaMemcpyDeviceToHost));
        double kinetic=0;for(int i=0;i<N;i++)kinetic+=.5*mass(i)*dot(v[i],v[i])/conversion;
        return std::pair<double,double>(kinetic+std::accumulate(e.begin(),e.end(),0.),2*kinetic/(3*N*kb));
    };
    for(int t=0;t<30;t++)step();auto initial=thermo();int builds=0;
    auto start=std::chrono::steady_clock::now();for(int t=0;t<nsteps;t++)builds+=step();
    CK(cudaStreamSynchronize(st));double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    auto final=thermo();
    std::printf("whole_md atoms=%d steps=%d ns_atom_step=%.6f rebuilds=%d T_start=%.4f T_end=%.4f dE_meV_atom=%.7g\n",
                N,nsteps,1e9*sec/(N*double(nsteps)),builds,initial.second,final.second,1000*(final.first-initial.first)/N);
    return std::isfinite(final.first) && std::isfinite(final.second) && final.second<900 ? 0 : 4;
}
