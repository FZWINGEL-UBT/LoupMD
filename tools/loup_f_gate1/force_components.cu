// Diagnostic only. In ordinary P14 the energy is linear in three disjoint
// output blocks. Differentiate each term with the native FP64 evaluator;
// do not detach packet inputs or fit any parameters to the panel.
#include "loup_f_model.cuh"
#include <array>
#include <cstdio>

using namespace loup_f_g1;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: force_components CHECKPOINT HEAD PANEL.xyz\n");
        return 2;
    }
    LoupFModel<double> model;
    std::string err;
    std::vector<Frame> frames;
    if (!model.load_ckpt(argv[1], &err) ||
        !read_extxyz_checked(argv[3], model.vocab, argv[2], 1., false, frames, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto& c = model.cfg;
    if (c.p_dim != 14 || c.message_pass || c.tail_k || c.coll_on || c.pair_context) {
        std::fprintf(stderr, "force components require ordinary P14 without extra energy terms\n");
        return 2;
    }
    if (frames.empty()) return 1;
    const ZblTable core(c.zbl_on, model.vocab);
    const int offsets[] = {c.off.u_head, c.off.u_exp, c.off.theta_tm};
    const int counts[] = {c.n_heads*c.S*c.H1, c.S*c.H_exp, c.n_tm};
    DevBatch<double> batch;
    std::vector<const Frame*> chunk;
    std::array<std::vector<double>, 4> forces;
    std::printf("frame,atom,Z,axis,reference,total,core,head,expert,packet\n");
    for (size_t start = 0; start < frames.size(); start += 32) {
        chunk.clear();
        for (size_t j = start; j < std::min(frames.size(),start+32); ++j) {
            auto& f = frames[j];
            if (!f.has_F || f.head_name != argv[2]) {
                std::fprintf(stderr, "frame %zu: wrong head or missing forces\n", j);
                return 1;
            }
            prepare_frame(f,c.rc1,c.rc2,0.,true,core);
            chunk.push_back(&f);
        }
        batch.upload(chunk,model.vocab);
        // d_P is scratch, d_ema stays immutable. Reconstruct the unmodified
        // prediction independently, so a missing channel fails closure.
        for (int path = 0; path < 4; ++path) {
            if (path == 0) {
                LFG1_CUDA_CHECK(cudaMemcpyAsync(model.d_P,model.d_ema,c.off.total*sizeof(double),cudaMemcpyDeviceToDevice));
            } else {
                for (int k = 0; k < 3; ++k) {
                    const size_t bytes = counts[k]*sizeof(double);
                    double* dst = model.d_P+offsets[k];
                    if (path == k+1) {
                        LFG1_CUDA_CHECK(cudaMemcpyAsync(dst,model.d_ema+offsets[k],bytes,cudaMemcpyDeviceToDevice));
                    } else {
                        LFG1_CUDA_CHECK(cudaMemsetAsync(dst,0,bytes));
                    }
                }
            }
            model.eval_primal(batch,model.d_P);
            forces[path].resize(3*size_t(batch.N));
            LFG1_CUDA_CHECK(cudaMemcpy(forces[path].data(),model.d_F,forces[path].size()*sizeof(double),cudaMemcpyDeviceToHost));
        }
        size_t k = 0;
        for (size_t j = 0; j < chunk.size(); ++j) {
            const Frame& f = *chunk[j];
            for (int i = 0; i < 3*f.n; ++i, ++k) {
                const double z = f.F_zbl[i], total = z+forces[0][k];
                const double h = forces[1][k], e = forces[2][k], p = forces[3][k];
                const double delta = total-(z+h+e+p);
                if (!std::isfinite(delta) || !std::isfinite(f.F[i]) ||
                    std::abs(delta)>1e-9*(1+std::abs(z)+std::abs(h)+std::abs(e)+std::abs(p))) {
                    std::fprintf(stderr,"frame %zu component %d: invalid decomposition %.12g\n",start+j,i,delta);
                    return 1;
                }
                std::printf("%zu,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                            start+j,i/3,f.Z[i/3],i%3,f.F[i],total,z,h,e,p);
            }
        }
    }
    return std::fflush(stdout) != 0 || std::ferror(stdout);
}
