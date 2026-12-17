// SPDX-License-Identifier: GPL-2.0-only
// Frozen V35 P14 -> V40 response diagnostic, not a trainer. See docs/loup_f3r/DATA.md.
// As in force_components.cu, always differentiate the whole potential. Never
// detach packet or gate inputs: fixed parameters do not imply fixed features.
#include "loup_f_model.cuh"
#include <array>
#include <fstream>
#include <stdexcept>

namespace {
using namespace loup_f_g1;
using Model = LoupFModel<double>;
using Coeff = std::array<double, 8>;
using Row = std::array<double, 9>;
using Scores = std::array<double, 4>;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Model and DevBatch carry the exact checkpoint gauges and analytic core.
// The result is prediction minus reference, with E per atom, tensile stress
// (xx yy zz xy xz yz) and forces. The same constant cancels from each column.
struct Response {
    Model base, lifted;
    DevBatch<double> batch;
    std::vector<double> e, f, w, residual;
    int offset[8];
    double original[8];
    double lift_max = 0, closure_max = 0;

    explicit Response(const char* path) {
        std::string err;
        Model::CkptData ck;
        if (!Model::read_ckpt_file(path, ck, &err)) throw std::runtime_error(err);
        auto c = ck.cfg;
        require(c.p_dim == 14 && c.n_tm == 36 && c.spline_knots == 16 && c.spline_degree == 3 &&
                !c.bond_joint && !c.pair_context && !c.message_pass && !c.tail_k && !c.coll_on &&
                c.ordered == 1 && c.site_rank == 16 && c.S == 83 && c.n_heads == 2 &&
                c.off.total == 721767 && c.zbl_on == 2, "expected archived V35 control");
        base.init(c, ck.vocab, 1);
        base.cfg = c; // restore checkpoint standardization after finalize_layout
        LFG1_CUDA_CHECK(cudaMemcpy(base.d_ema, ck.dE.data(), ck.dE.size()*sizeof(double), cudaMemcpyHostToDevice));
        c.bond_joint = 1;
        c.off.total += loup_f::B2P_JOINT_PARAMS;
        require(c.valid_joint(), "ineligible joint configuration");
        lifted.init(c, ck.vocab, 1);
        require(lifted.cfg.off.total == c.off.total && c.joint_offset() == base.cfg.off.total,
                "incompatible joint layout");
        lifted.cfg = c;
        ck.dE.insert(ck.dE.end(), {0., 0., .75, .5, 0., 0., -.75, .5});
        LFG1_CUDA_CHECK(cudaMemcpy(lifted.d_P, ck.dE.data(), ck.dE.size()*sizeof(double), cudaMemcpyHostToDevice));
        // Two even P14 channel blocks: 6 upper-triangle S, 3 V, 1 Q.
        for (int k = 0; k < 2; ++k) {
            offset[2*k] = c.off.theta_tm + 10*k + 9;           // Q_k : Q_k
            offset[2*k+1] = c.off.theta_tm + 10*k + 3*k;       // S_k[k,k]
            offset[4+2*k] = c.joint_offset() + 4*k;            // a_k
            offset[5+2*k] = c.joint_offset() + 4*k + 1;        // b_k
        }
        for (int j = 0; j < 8; ++j) original[j] = ck.dE[offset[j]];
    }

    void evaluate(Model& model, double* params, const std::vector<const Frame*>& frames) {
        model.eval_primal(batch, params, true, false);
        auto get = [](std::vector<double>& dst, double* src, size_t count) {
            dst.resize(count);
            LFG1_CUDA_CHECK(cudaMemcpy(dst.data(), src, count*sizeof(double), cudaMemcpyDeviceToHost));
        };
        get(e, model.d_E, batch.B);
        get(f, model.d_F, 3*batch.N);
        get(w, model.d_W6, 6*batch.B);
        residual.resize(7*batch.B + 3*batch.N);
        int a = 0, i = 0;
        for (int b = 0; b < batch.B; ++b) {
            residual[i++] = (e[b] - batch.h_Eref[b])/frames[b]->n;
            for (int j = 6*b; j < 6*(b+1); ++j)
                residual[i++] = (w[j] - batch.h_Sref[j])/frames[b]->vol;
            for (int j = 0; j < 3*frames[b]->n; ++j, ++a)
                residual[i++] = f[a] - batch.h_Fref[a];
        }
        for (double v : residual) require(std::isfinite(v), "non-finite E/F/S");
    }

    void perturb(int j, double delta) {
        double value = original[j] + delta;
        LFG1_CUDA_CHECK(cudaMemcpy(lifted.d_P+offset[j], &value, sizeof(value), cudaMemcpyHostToDevice));
    }

    void chunk(const std::vector<const Frame*>& frames, const std::vector<Coeff>& coeff,
               bool first, std::ofstream& out) {
        batch.upload(frames, base.vocab);
        evaluate(base, base.d_ema, frames);
        // TRAIN needs every column. On DEV we only need the three fixed
        // combinations; additionally audit closure on the first pack per head.
        bool train = coeff.size() == 1;
        bool check = train || first;
        std::vector<Scores> scores(train ? 0 : residual.size());
        for (size_t i = 0; i < scores.size(); ++i) scores[i][0] = residual[i];
        std::vector<Row> rows(check ? residual.size() : 0);
        for (size_t i = 0; i < rows.size(); ++i) rows[i][0] = residual[i];
        if (check) {
            evaluate(lifted, lifted.d_P, frames);
            for (size_t i = 0; i < rows.size(); ++i)
                lift_max = std::max(lift_max, std::abs(rows[i][0]-residual[i]));
            require(lift_max < 1e-8, "zero lift changed V35 E/F/S");
            for (int j = 0; j < 8; ++j) {
                perturb(j, 1.);
                evaluate(lifted, lifted.d_P, frames);
                for (size_t i = 0; i < rows.size(); ++i) rows[i][j+1] = residual[i]-rows[i][0];
                perturb(j, 0.);
            }
        }
        for (size_t m = 0; m < coeff.size(); ++m) {
            const auto& delta = coeff[m];
            for (int j = 0; j < 8; ++j) perturb(j, delta[j]);
            evaluate(lifted, lifted.d_P, frames);
            for (size_t i = 0; i < scores.size(); ++i) scores[i][m+1] = residual[i];
            for (size_t i = 0; i < rows.size(); ++i) {
                double sum = rows[i][0];
                for (int j = 0; j < 8; ++j) sum += delta[j]*rows[i][j+1];
                closure_max = std::max(closure_max, std::abs(sum-residual[i]));
            }
        }
        if (check) for (int j = 0; j < 8; ++j) perturb(j, 0.);
        require(closure_max < 1e-8, "non-affine E/F/S response");
        if (train) out.write(reinterpret_cast<const char*>(rows.data()), rows.size()*sizeof(Row));
        else out.write(reinterpret_cast<const char*>(scores.data()), scores.size()*sizeof(Scores));
    }
};

void run(char** args) {
    Response response(args[1]);
    const auto& c = response.base.cfg;
    ZblTable core(c.zbl_on, response.base.vocab);
    std::ifstream input(args[2]);
    std::vector<Coeff> coeff;
    while ((input >> std::ws) && !input.eof()) {
        auto& row = coeff.emplace_back();
        for (double& value : row) require(bool(input >> value) && std::isfinite(value), "bad coefficients");
    }
    require(coeff.size() == 1 || coeff.size() == 3, "expected one TRAIN audit or three DEV contrasts");
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(args[3], std::ios::binary);
    std::vector<const Frame*> chunk;
    for (int h = 0; h < 2; ++h) {
        const char* head = h ? "omat24" : "matpes";
        std::vector<Frame> frames;
        std::string err;
        if (!read_extxyz_checked(args[4+h], response.base.vocab, head, 1., false, frames, &err))
            throw std::runtime_error(err);
        require(!frames.empty(), "empty split");
        bool first = true;
        for (int j = 0; j < 8; ++j) response.perturb(j, 0.);
        for (auto& f : frames) {
            prepare_frame(f, c.rc1, c.rc2, 0., true, core);
            require(f.head_name == head && f.has_E && f.has_F && f.has_S && f.vol > 1e-9, "bad E/F/S frame");
            chunk.push_back(&f);
            if (chunk.size() == 32 || &f == &frames.back()) {
                response.chunk(chunk, coeff, first, out);
                first = false;
                chunk.clear();
            }
        }
    }
    out.close();
    std::printf("[Response] lift=%.12g closure=%.12g\n", response.lift_max, response.closure_max);
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 6, "usage: joint_response B0.loupf AUDIT.txt OUT.f64 MAT.xyz OMAT.xyz");
        run(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
