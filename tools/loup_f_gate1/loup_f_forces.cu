// FP32 EMA producer for compare_forces.py. stdout is reserved for CSV data.
#include "loup_f_model.cuh"
#include <cstdio>

using namespace loup_f_g1;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: loup_f_forces CHECKPOINT HEAD VALID.xyz\n");
        return 2;
    }
    LoupFModel<float> model;
    std::vector<Frame> frames;
    std::string err;
    if (!model.load_ckpt(argv[1], &err) ||
        !read_extxyz_checked(argv[3], model.vocab, argv[2], 1., false, frames, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (frames.empty()) return 1;
    const auto& c = model.cfg;
    const ZblTable core(c.zbl_on, model.vocab);
    DevBatch<float> batch;
    std::vector<const Frame*> chunk;
    std::vector<float> force;
    std::printf("# zbl=%d\nframe,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz\n", c.zbl_on);
    for (size_t start = 0; start < frames.size(); start += 32) {
        chunk.clear();
        for (size_t j = start; j < std::min(frames.size(), start + 32); ++j) {
            Frame& f = frames[j];
            if (f.head_name != argv[2] || !f.has_F) {
                std::fprintf(stderr, "frame %zu: wrong head or missing reference forces\n", j);
                return 1;
            }
            build_frame_neighbors(f, c.rc1, c.rc2, c.tail_k ? c.rc_tail : 0.);
            precompute_frame_zbl(f, core);
            chunk.push_back(&f);
        }
        batch.upload(chunk, model.vocab);
        model.eval_primal(batch, model.d_ema);
        force.resize(3 * size_t(batch.N));
        LFG1_CUDA_CHECK(cudaMemcpy(force.data(), model.d_F, force.size() * sizeof(float), cudaMemcpyDeviceToHost));
        size_t k = 0;
        for (size_t j = 0; j < chunk.size(); ++j) {
            const Frame& f = *chunk[j];
            for (int i = 0; i < f.n; ++i) {
                double pred[3];
                for (int d = 0; d < 3; ++d) {
                    // d_F is the residual. Restore the checkpoint's analytic core exactly once.
                    pred[d] = double(force[k++]) + f.F_zbl[3*i+d];
                    if (!std::isfinite(pred[d]) || !std::isfinite(f.F[3*i+d])) {
                        std::fprintf(stderr, "frame %zu atom %d: nonfinite force\n", start+j, i);
                        return 1;
                    }
                }
                std::printf("%zu,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", start+j, i, f.Z[i],
                            f.F[3*i], f.F[3*i+1], f.F[3*i+2], pred[0], pred[1], pred[2]);
            }
        }
    }
    return std::fflush(stdout) != 0 || std::ferror(stdout);
}
