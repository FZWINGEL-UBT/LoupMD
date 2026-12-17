// SPDX-License-Identifier: GPL-2.0-only
// Frozen V35 P14 -> V40/V41/V42 response diagnostic. See docs/loup_f3r/DATA.md.
// As in force_components.cu, always differentiate the whole potential. Never
// detach packet or gate inputs: fixed parameters do not imply fixed features.
#include "loup_f_model.cuh"
#include <array>
#include <chrono>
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

    std::ifstream controls;

    std::array<double, 12> angular{};

    Response(const char* path, const char* cache, bool site) {
        const bool scalar = cache != nullptr;
        if (scalar) {
            controls.exceptions(std::ios::badbit | std::ios::failbit);
            controls.open(cache, std::ios::binary);
        }
        std::string err;
        Model::CkptData ck;
        if (!Model::read_ckpt_file(path, ck, &err)) throw std::runtime_error(err);
        auto c = ck.cfg;
        require(c.p_dim == 14 && c.n_tm == 36 && c.spline_knots == 16 && c.spline_degree == 3 &&
                !c.joint_size() && !c.site_joint && !c.pair_context && !c.message_pass && !c.tail_k && !c.coll_on &&
                c.ordered == 1 && c.site_rank == 16 && c.S == 83 && c.n_heads == 2 &&
                c.off.total == 721767 && c.zbl_on == 2, "expected archived V35 control");
        base.init(c, ck.vocab, 1);
        base.cfg = c; // restore checkpoint standardization after finalize_layout
        LFG1_CUDA_CHECK(cudaMemcpy(base.d_ema, ck.dE.data(), ck.dE.size()*sizeof(double), cudaMemcpyHostToDevice));
        if (site) {
            c.site_joint = 1;
            c.off.total += SITE_JOINT_PARAMS;
            require(c.valid_site_joint() && c.site_joint_offset() == base.cfg.off.total, "ineligible site lift");
            ck.dE.resize(c.off.total);
            c.init_site_joint(ck.dE, true);
            // Report the fraction of each unit row on Gram and Gaunt inputs.
            const double* p = ck.dE.data()+c.site_joint_offset();
            for (int j = 0; j < 4; ++j) require(p[j] == 0., "nonzero gain in site lift");
            for (int j = 0; j < 12; ++j) {
                double norm2 = 0;
                for (int i = 0; i < c.D_in1; ++i) {
                    double a = p[4+j*c.D_in1+i];
                    norm2 += a*a;
                    if (i >= c.R0*c.CG) angular[j] += a*a;
                }
                require(std::abs(norm2-1.) < 1e-8, "expected unit hidden directions");
                angular[j] = std::sqrt(angular[j]);
            }
        } else {
            c.scalar_joint = scalar;
            c.bond_joint = !scalar;
            c.off.total += c.joint_size();
            require(c.valid_joint() && c.joint_offset() == base.cfg.off.total, "ineligible joint configuration");
            if (scalar) {
                for (int k = 0; k < 2; ++k)
                    ck.dE.insert(ck.dE.end(), {0., 0., .5, -.25, .5, .25});
            } else {
                ck.dE.insert(ck.dE.end(), {0., 0., .75, .5, 0., 0., -.75, .5});
            }
        }
        lifted.init(c, ck.vocab, 1);
        require(lifted.cfg.off.total == c.off.total, "incompatible joint layout");
        lifted.cfg = c;
        require(ck.dE.size() == size_t(c.off.total), "incompatible joint tail");
        LFG1_CUDA_CHECK(cudaMemcpy(lifted.d_P, ck.dE.data(), ck.dE.size()*sizeof(double), cudaMemcpyHostToDevice));
        // Two even P14 channel blocks: 6 upper-triangle S, 3 V, 1 Q.
        for (int k = 0; k < 2; ++k) {
            offset[2*k] = c.off.theta_tm + 10*k + 9;           // Q_k : Q_k
            offset[2*k+1] = c.off.theta_tm + 10*k + 3*k;       // S_k[k,k]
            offset[4+2*k] = site ? c.site_joint_offset()+2*k : c.joint_offset()+k*(c.joint_size()/2);
            offset[5+2*k] = offset[4+2*k] + 1;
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

    // Unlike V40/41, the amplitude changes the site MLP and the P14
    // emitter. Always evaluate the complete model, including cross terms.
    void sample(const std::vector<const Frame*>& frames, const std::vector<Coeff>& points,
                std::ofstream& out) {
        batch.upload(frames, base.vocab);
        const size_t n = 7*batch.B + 3*batch.N;
        std::vector<double> values(n*points.size());
        for (size_t j = 0; j < points.size(); ++j) {
            for (int k = 0; k < 8; ++k) perturb(k, points[j][k]);
            evaluate(lifted, lifted.d_P, frames);
            for (size_t i = 0; i < n; ++i) values[i*points.size()+j] = residual[i];
        }
        out.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(double));
    }

    void chunk(const std::vector<const Frame*>& frames, const std::vector<Coeff>& coeff,
               bool first, std::ofstream& out) {
        batch.upload(frames, base.vocab);
        const size_t n = 7*batch.B + 3*batch.N;
        const bool train = coeff.size() == 1;
        const bool check = train || first;
        const bool cached = controls.is_open();
        std::vector<Scores> scores(train ? 0 : n);
        std::vector<Row> rows(check ? n : 0);
        // Reuse only B0 and P14 from the corresponding signed V40 pack.
        // Overwrite every candidate column. Verify shared controls on the
        // first pack of each head, including the direct old-only DEV score.
        if (cached) {
            if (train) controls.read(reinterpret_cast<char*>(rows.data()), n*sizeof(Row));
            else controls.read(reinterpret_cast<char*>(scores.data()), n*sizeof(Scores));
        }
        if (!cached || first) {
            evaluate(base, base.d_ema, frames);
            for (size_t i = 0; i < n; ++i) {
                if (cached) {
                    double previous = train ? rows[i][0] : scores[i][0];
                    require(std::abs(previous-residual[i]) < 1e-8, "changed cached base");
                }
                if (!train) scores[i][0] = residual[i];
                if (check) rows[i][0] = residual[i];
            }
        }
        if (check) {
            evaluate(lifted, lifted.d_P, frames);
            for (size_t i = 0; i < rows.size(); ++i)
                lift_max = std::max(lift_max, std::abs(rows[i][0]-residual[i]));
            require(lift_max < 1e-8, "zero lift changed V35 E/F/S");
            for (int j = cached && !first ? 4 : 0; j < 8; ++j) {
                perturb(j, 1.);
                evaluate(lifted, lifted.d_P, frames);
                for (size_t i = 0; i < n; ++i) {
                    double column = residual[i]-rows[i][0];
                    if (cached && train && j < 4)
                        require(std::abs(rows[i][j+1]-column) < 1e-8, "changed P14 response");
                    else rows[i][j+1] = column;
                }
                perturb(j, 0.);
            }
        }
        for (size_t m = cached && !check ? 1 : 0; m < coeff.size(); ++m) {
            const auto& delta = coeff[m];
            for (int j = 0; j < 8; ++j) perturb(j, delta[j]);
            evaluate(lifted, lifted.d_P, frames);
            for (size_t i = 0; i < scores.size(); ++i) {
                if (cached && !m) require(std::abs(scores[i][1]-residual[i]) < 1e-8, "changed P14 score");
                scores[i][m+1] = residual[i];
            }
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

void run(char** args, const char* cache, bool site) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const int lo = site ? std::stoi(args[7]) : 0;
    const int hi = site ? std::stoi(args[8]) : 0;
    if (site) require(0 <= lo && lo < hi, "invalid response window");
    Response response(args[1], cache, site);
    const auto& c = response.base.cfg;
    ZblTable core(c.zbl_on, response.base.vocab);
    std::ifstream input(args[2]);
    std::vector<Coeff> coeff;
    while ((input >> std::ws) && !input.eof()) {
        auto& row = coeff.emplace_back();
        for (double& value : row) require(bool(input >> value) && std::isfinite(value), "bad coefficients");
    }
    if (site) require(coeff.size() == 17 || coeff.size() == 2, "expected site stencil or direct predictions");
    else require(coeff.size() == 1 || coeff.size() == 3, "expected one TRAIN audit or three DEV contrasts");
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(args[3], std::ios::binary);
    std::vector<const Frame*> chunk;
    int index = 0;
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
            ++index;
            if (site && (index <= lo || index > hi)) continue;
            prepare_frame(f, c.rc1, c.rc2, 0., true, core);
            require(f.head_name == head && f.has_E && f.has_F && f.has_S && f.vol > 1e-9, "bad E/F/S frame");
            chunk.push_back(&f);
            if (chunk.size() == 32 || &f == &frames.back() || (site && index == hi)) {
                if (site) response.sample(chunk, coeff, out);
                else response.chunk(chunk, coeff, first, out);
                first = false;
                chunk.clear();
            }
        }
    }
    if (cache) require(response.controls.peek() == EOF, "trailing cached controls");
    out.close();
    if (site) {
        require(hi <= index, "window exceeds dataset");
        const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
        std::printf("[Site] samples=%zu seconds=%.6f angular=", coeff.size(), seconds);
        for (double v : response.angular) std::printf(" %.12g", v);
        std::printf("\n");
    } else std::printf("[Response] lift=%.12g closure=%.12g\n", response.lift_max, response.closure_max);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool site = argc == 9 && std::string(argv[6]) == "--site-joint";
        require(argc == 6 || (argc == 8 && std::string(argv[6]) == "--scalar-from") || site,
                "usage: joint_response B0.loupf AUDIT.txt OUT.f64 MAT.xyz OMAT.xyz "
                "[--scalar-from V40.f64 | --site-joint FIRST END]");
        run(argv, argc == 8 ? argv[7] : nullptr, site);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
