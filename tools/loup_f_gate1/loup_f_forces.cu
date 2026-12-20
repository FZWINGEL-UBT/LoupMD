// FP32 EMA producer for compare_forces.py. stdout is reserved for CSV data.
#include "loup_f_model.cuh"
#include <cstdio>
#include <cstring>

using namespace loup_f_g1;

// Keep the force CSV unchanged. Never overwrite another run's sidecar or
// leave an apparently complete file after a label or output error.
struct EnergyResiduals {
    const char* path = nullptr;
    FILE* file = nullptr;
    ~EnergyResiduals() {
        if (file) std::fclose(file);
        if (path) std::remove(path);
    }
};

int main(int argc, char** argv) {
    if (argc != 4 && !(argc == 6 && std::strcmp(argv[4], "--energy-residuals") == 0)) {
        std::fprintf(stderr, "usage: loup_f_forces CHECKPOINT HEAD VALID.xyz [--energy-residuals NEW.csv]\n");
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
    EnergyResiduals energy;
    if (argc == 6) {
        energy.file = std::fopen(argv[5], "wx");
        if (!energy.file) {
            std::perror(argv[5]);
            return 1;
        }
        energy.path = argv[5];
        if (std::fputs("frame,atoms,residual_eV_atom\n", energy.file) < 0) return 1;
    }
    const auto& c = model.cfg;
    const ZblTable core(c.zbl_on, model.vocab);
    DevBatch<float> batch;
    std::vector<const Frame*> chunk;
    std::vector<float> force;
    std::printf("# zbl=%d\nframe,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz\n", c.zbl_on);
    constexpr size_t chunk_size = 32;
    for (size_t start = 0; start < frames.size(); start += chunk_size) {
        chunk.clear();
        for (size_t j = start; j < std::min(frames.size(), start + chunk_size); ++j) {
            Frame& f = frames[j];
            if (f.head_name != argv[2] || !f.has_F) {
                std::fprintf(stderr, "frame %zu: wrong head or missing reference forces\n", j);
                return 1;
            }
            if (energy.file && !f.has_E) {
                std::fprintf(stderr, "frame %zu: missing reference energy\n", j);
                return 1;
            }
            prepare_frame(f,c.rc1,c.rc2,c.tail_k ? c.rc_tail : 0.,c.p_dim>0,core);
            chunk.push_back(&f);
        }
        batch.upload(chunk, model.vocab);
        model.eval_primal(batch, model.d_ema);
        force.resize(3 * size_t(batch.N));
        LFG1_CUDA_CHECK(cudaMemcpy(force.data(), model.d_F, force.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (energy.file) {
            float predicted[chunk_size];
            LFG1_CUDA_CHECK(cudaMemcpy(predicted, model.d_E, chunk.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < chunk.size(); ++j) {
                // Same signed prediction - reference as evaluate_frames_chunked.
                // batch.h_Eref already subtracts E0 and the analytic core once.
                const int n = chunk[j]->n;
                const double de = (double(predicted[j]) - double(batch.h_Eref[j])) / n;
                if (!std::isfinite(de)) {
                    std::fprintf(stderr, "frame %zu: nonfinite energy residual\n", start+j);
                    return 1;
                }
                if (std::fprintf(energy.file, "%zu,%d,%.17g\n", start+j, n, de) < 0) return 1;
            }
        }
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
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) return 1;
    if (energy.file) {
        const int status = std::fclose(energy.file);
        energy.file = nullptr;
        if (status != 0) return 1;
        energy.path = nullptr;
    }
    return 0;
}
