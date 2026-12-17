// SPDX-License-Identifier: GPL-2.0-only
// FP64 EMA force stencil for harmonic.py. No optimizer or trajectory batching.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "check.cuh"

namespace md {
namespace {
void emit(const std::vector<double>& x) {
    require(std::fwrite(x.data(),sizeof(double),x.size(),stdout)==x.size(),"writing harmonic tape");
}

// DevBatch and the ZBL baseline consume the CSR displacement vectors, not
// f.pos. Keep each periodic image fixed, including for self-image edges.
struct Shift { double* dest; double base; int sign; };
void stencil(const Checkpoint& ck,Frame& f,double fine) {
    // Unlike the MD check harness, there is no Potential constructor here.
    upload_gaunt_tables(0,ck.cfg.extra_gaunt);
    Oracle<double> fp64(ck);
    auto& batch=fp64.batch;
    auto& model=fp64.model;
    const std::vector<const Frame*> frame{&f};
    std::vector<double> force(3*f.n);
    auto eval=[&]() {
        precompute_frame_zbl(f,fp64.core);
        batch.upload(frame,model.vocab);
        model.eval_primal(batch,fp64.ema.p,true,false);
        CUDA_CHECK_THROW(cudaMemcpy(force.data(),model.d_F,force.size()*sizeof(double),cudaMemcpyDeviceToHost));
        for (size_t i=0;i<force.size();++i) force[i]+=f.F_zbl[i];
        emit(force);
    };
    // Same force layout as the balance curvature tapes: +h,-h pairs in
    // Cartesian order, then the undisplaced center, once for each width.
    std::vector<Shift> affected;
    for (double h:{2*fine,fine}) {
        for (int k=0;k<3*f.n;++k) {
            affected.clear();
            for (EdgeList* list:{&f.csr1,&f.csr2}) {
                auto& d=k%3==0 ? list->dx : k%3==1 ? list->dy : list->dz;
                for (int i=0;i<f.n;++i) for (int e=list->row[i];e<list->row[i+1];++e) {
                    int sign=(list->col[e]==k/3)-(i==k/3);
                    if (sign) affected.push_back({&d[e],d[e],sign});
                }
            }
            for (double delta:{h,-h}) {
                for (const auto& a:affected) *a.dest=a.base+a.sign*delta;
                eval();
            }
            for (const auto& a:affected) *a.dest=a.base;
        }
        eval();
    }
}
} // namespace
} // namespace md

int main(int argc,char** argv) try {
    using namespace md;
    require(argc>=6,"usage: harmonic CHECKPOINT HEAD XYZ FRAME SEED [SEED ...] (binary stdout)");
    int index;
    require(parse_strict_int(argv[4],index) && index>=0,"invalid frame");
    Checkpoint ck;
    int head=read_checkpoint(argv[1],argv[2],ck);
    auto frames=load_extxyz(argv[3],argv[2]);
    require(index<int(frames.size()),"frame out of range");
    Frame f=std::move(frames[index]); frames.clear();
    require(f.n==40 && f.pbc[0] && f.pbc[1] && f.pbc[2],"expected periodic 40-atom probe");
    f.head_id=head;
    std::vector<double> mass;
    for (int z:f.Z) {
        int sp=ck.vocab.z_to_sp[z];
        require(sp>=0,"unknown species Z="+std::to_string(z));
        f.sp.push_back(sp);
        mass.push_back(kMass[z]);
    }
    constexpr double fine=1e-4, temp=300;
    build_frame_neighbors(f,ck.cfg.rc1,ck.cfg.rc2,0);
    // Flag possible cutoff crossings on either side of either cutoff. The
    // frozen topology itself is never extended with these extra images.
    EdgeList shell;
    build_frame_csr(f,std::max(ck.cfg.rc1,ck.cfg.rc2)+2*fine,shell);
    int near=0;
    for (int i=0;i<f.n;++i) for (int e=shell.row[i];e<shell.row[i+1];++e) {
        double r=std::hypot(shell.dx[e],shell.dy[e],shell.dz[e]);
        double support=ck.cfg.s1_radius(f.sp[i],f.sp[shell.col[e]]);
        if (std::min(std::abs(r-support),std::abs(r-ck.cfg.rc2))<=2*fine) ++near;
    }
    std::printf("{\"N\":%d,\"fs\":%.17g,\"kb\":%.17g,\"temp_K\":%.17g,\"fine_A\":%.17g,"
                "\"rc_A\":[%.17g,%.17g],\"fixed_edges\":[%zu,%zu],\"near_cutoff_edges\":%d,"
                "\"zbl\":%d,\"has_labels\":%d}\n",f.n,fs,kb,temp,fine,ck.cfg.rc1,ck.cfg.rc2,
                f.csr1.col.size(),f.csr2.col.size(),near,ck.cfg.zbl_on,int(f.has_F));
    emit(mass);
    if (f.has_F) emit(f.F);
    for (int i=5;i<argc;++i) {
        int seed;
        require(parse_strict_int(argv[i],seed) && seed>=0 && seed<INT_MAX,"invalid seed");
        emit(initial_velocities(mass,seed,temp));
    }
    stencil(ck,f,fine);
    return std::fflush(stdout)!=0 || std::ferror(stdout);
} catch (const std::exception& e) {
    std::fprintf(stderr,"harmonic: %s\n",e.what());
    return 1;
}
