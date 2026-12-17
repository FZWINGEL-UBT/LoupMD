// SPDX-License-Identifier: GPL-2.0-only
// Diagnose precision vs integration on the *same* native trajectory.
// This never substitutes forces, momenta, energies, or a shadow observable.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "check.cuh"

namespace md {
namespace {
// For each physical step dK = (v0+v1)/2 . dp exactly. Split the applied
// impulse into kicks from the FP64 reference at the actual stage positions
// and the remaining force discrepancy. This is a pathwise identity, NOT
// an estimate of the trajectory that an FP64 integrator would have taken.
struct WorkAudit {
    const Split& split;
    Oracle<double> oracle;
    const int dim;
    const double scale;
    // Buffer only independent reference queries, never batch MD steps.
    static constexpr int chunk=64;
    Device<double> samples;
    std::vector<double> host,vel,impulse,defect,edge,edge_error,F;
    std::vector<Frame> frames;
    std::vector<const Frame*> batch;
    double E[chunk],weight[chunk],pe[chunk],ke[chunk];
    int used=0,steps=0,queries=0;
    bool first=true,trial;
    double pe0=0,ke0=0,ref0=0,work=0,noise=0,peak=0,peak_noise=0,peak_readout=0,closure=0;
    double at_reference=0,at_noise=0,at_readout=0,at_total=0;
    int peak_step=0;

    WorkAudit(const Checkpoint& ck,const Frame& f,const Split& method)
        :split(method),oracle(ck),dim(3*f.n),scale(1000./f.n),host(chunk*3*dim),vel(dim),
         impulse(dim),defect(dim),edge(dim),edge_error(dim),F(chunk*dim),frames(chunk,f),trial(&method==&lob4) {
        samples.reserve(host.size());
        batch.reserve(chunk);
    }

    void record(cudaStream_t st,const double* pos,const double* force,int stage,
                const double* velocity=nullptr,const Sample* energy=nullptr) {
        // The extra startup prediction estimates a jerk, not an impulse.
        if (trial && stage) { trial=false; return; }
        // At startup the two active Lobatto probes are numbered 2,3.
        // Count captured samples here: the host reduction may lag by a chunk.
        if (stage && &split==&lob4 && queries+used<=2) --stage;
        require(stage>=0 && stage<split.stages && (stage!=0)==(velocity==nullptr),"unexpected kick index");
        double* dst=samples.p+used*3*dim;
        auto save=[&](double* out,const double* in) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(out,in,dim*sizeof(double),cudaMemcpyDeviceToDevice,st));
        };
        save(dst,pos); save(dst+dim,force);
        if (velocity) {
            save(dst+2*dim,velocity);
            pe[used]=energy->pe; ke[used]=energy->ke;
        }
        weight[used]=stage ? split.kick[stage] : 0.;
        if (++used==chunk) flush(st);
    }

    void flush(cudaStream_t st) {
        if (!used) return;
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        samples.get(host.data(),3*dim*used);
        auto& m=oracle.model;
        batch.clear();
        for (int j=0;j<used;++j) {
            Frame& f=frames[j];
            std::copy_n(host.data()+3*dim*j,dim,f.pos.begin());
            prepare_frame(f,m.cfg.rc1,m.cfg.rc2,0,m.cfg.p_dim!=0,oracle.core);
            batch.push_back(&f);
        }
        oracle.batch.upload(batch,m.vocab);
        m.eval_primal(oracle.batch,oracle.ema.p,true,false);
        CUDA_CHECK_THROW(cudaMemcpy(E,m.d_E,used*sizeof(double),cudaMemcpyDeviceToHost));
        CUDA_CHECK_THROW(cudaMemcpy(F.data(),m.d_F,used*dim*sizeof(double),cudaMemcpyDeviceToHost));
        for (int j=0;j<used;++j) {
            const Frame& f=frames[j];
            const double* native=host.data()+3*dim*j+dim;
            const bool endpoint=weight[j]==0.;
            double reference=E[j]+f.E_zbl;
            // Fixed head and composition: constant offsets cancel.
            if (first) {
                require(endpoint,"missing initial endpoint");
                pe0=pe[j]; ke0=ke[j]; ref0=reference;
            }
            for (int k=0;k<dim;++k) {
                const double ref=F[j*dim+k]+f.F_zbl[k], err=native[k]-ref;
                if (!endpoint) {
                    impulse[k]+=weight[j]*ref;
                    defect[k]+=weight[j]*err;
                } else {
                    const double v=native[dim+k];
                    if (!first) {
                        const double h=0.5*fs*(vel[k]+v);
                        work+=h*(impulse[k]+split.kick[0]*(edge[k]+ref));
                        noise+=h*(defect[k]+split.kick[0]*(edge_error[k]+err));
                    }
                    vel[k]=v; edge[k]=ref; edge_error[k]=err;
                    impulse[k]=defect[k]=0.;
                }
            }
            if (!endpoint) continue;
            if (!first) ++steps;
            first=false;
            const double native_delta=scale*((pe[j]-pe0)+(ke[j]-ke0));
            const double path=scale*((reference-ref0)+work);
            const double kick=scale*noise;
            const double readout=scale*((pe[j]-pe0)-(reference-ref0));
            const double gap=std::abs(native_delta-path-kick-readout);
            require(std::isfinite(gap) && gap<1.e-7,"impulse closure failed at step "+std::to_string(steps));
            closure=std::max(closure,gap);
            if (std::abs(native_delta)>peak) {
                peak=std::abs(native_delta); peak_step=steps; at_total=native_delta;
                at_reference=path; at_noise=kick; at_readout=readout;
            }
            peak_noise=std::max(peak_noise,std::abs(kick));
            peak_readout=std::max(peak_readout,std::abs(readout));
            if (steps%1000==0) std::printf("work step=%d native=%.12g path=%.12g impulse=%.12g readout=%.12g\n",
                                           steps,native_delta,path,kick,readout);
        }
        queries+=used;
        used=0;
    }
    void finish(cudaStream_t st) {
        flush(st);
        require(queries==1+split.stages*steps,"missing or duplicate reference kicks");
        std::printf("WORK method=%s steps=%d queries=%d peak_step=%d native=%.12g path=%.12g impulse=%.12g "
                    "readout=%.12g max_impulse=%.12g max_readout=%.12g max_closure=%.12g units=meV/atom\n",
                    split.name,steps,queries,peak_step,at_total,at_reference,at_noise,at_readout,peak_noise,peak_readout,closure);
    }
};
} // namespace
} // namespace md

int main(int argc,char** argv) try {
    using namespace md;
    require(argc==7,"usage: oracle_work CHECKPOINT HEAD XYZ SEED STEPS verlet|lob4|4mn");
    Options o;
    o.mode="nve"; o.head=argv[2]; o.xyz=argv[3];
    require(parse_strict_int(argv[4],o.seed) && o.seed>=0,"invalid seed");
    require(parse_strict_int(argv[5],o.steps) && o.steps>0 && o.steps<INT_MAX/5,"invalid step count");
    const std::string method=argv[6];
    if (method=="lob4") o.integrator=&lob4;
    else if (method=="4mn") o.integrator=&four_mn;
    else require(method=="verlet","unsupported splitting");
    Checkpoint ck;
    read_checkpoint(argv[1],o.head,ck);
    std::vector<Frame> frames;
    std::string err;
    if (!read_extxyz_checked(o.xyz,ck.vocab,o.head,1.,false,frames,&err)) throw std::runtime_error(err);
    require(frames.size()==1,"expected a single periodic input");
    const Frame& f=frames[0];
    require(f.pbc[0] && f.pbc[1] && f.pbc[2],"expected periodic input");
    upload_gaunt_tables(0,ck.cfg.extra_gaunt);
    WorkAudit audit(ck,f,*o.integrator);
    System system(ck,f,o);
    return system.run(f,o,nullptr,&audit) ? 0 : 2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"oracle_work: %s\n",e.what());
    return 1;
}
