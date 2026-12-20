// SPDX-License-Identifier: GPL-2.0-only
// Inference-only cross-engine check of Wu et al. (arXiv:2612.16718) MIRAP-S/M.
// mirap_public.py supplies the folded tables and independent MDAPY CPU results.
#include <fstream>
#include "../loup_f_gate1/loup_f_model.cuh"

namespace {
using namespace loup_f_g1;
using Values = std::vector<double>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Values read_block(std::ifstream& input, size_t count) {
    Values block(count);
    input.read(reinterpret_cast<char*>(block.data()), count*sizeof(double));
    require(bool(input), "truncated public weights");
    return block;
}

Values fetch(const double* src, size_t count) {
    Values result(count);
    LFG1_CUDA_CHECK(cudaMemcpy(result.data(), src, count*sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

struct Error {
    double peak = 0;
    bool ok = true;
    void add(double got, double ref, double atol, double rtol) {
        double delta = std::abs(got-ref);
        require(std::isfinite(delta), "non-finite parity comparison");
        peak = std::max(peak, delta);
        ok &= delta <= atol + rtol*std::abs(ref);
    }
};

void check(const std::string& root, bool medium) {
    const int dim = medium ? 393 : 119;
    auto frames = load_extxyz(root+"/probes.xyz", "omat24", "public");
    Vocab vocab;
    vocab.get_or_add_head("omat24");
    for (auto& f : frames) {
        require(f.has_E && f.has_F && f.has_S, "missing MDAPY prediction");
        for (int z : f.Z) f.sp.push_back(vocab.get_or_add_z(z,medium ? 4 : 3));
    }
    require(frames.size()==12 && vocab.S==11, "wrong public case set");
    const ZblTable core(3,vocab);
    std::vector<const Frame*> chunk;
    for (auto& f : frames) {
        prepare_frame(f,6.,5.,0.,false,core);
        chunk.push_back(&f);
    }
    std::ifstream input(root+"/folded.bin", std::ios::binary);
    vocab.e0 = read_block(input,vocab.S);
    vocab.mirap_stats = read_block(input,2*dim);
    const auto table = read_block(input,vocab.S*9*(medium ? 36 : 24));
    const mirap::Layout layout(vocab.S,1,medium);
    require(layout.fit-layout.desc==(medium ? 460 : 148) &&
            layout.total-layout.fit==mirap::FitLayout(vocab.S,1,medium).total,
            "incompatible MIRAP layout");
    const auto weights = read_block(input,layout.total-layout.desc);
    require(input.peek()==EOF, "trailing public weights");

    DevBatch<double> b;
    b.upload(chunk,vocab);
    LoupFModel<double> model;
    model.cfg = LoupFConfig::mirap_config(vocab,medium);
    model.vocab = vocab;
    model.ensure_scratch(b.B,b.N);
    // External table bypasses the FiLM compiler only. No trainable checkpoint
    // is constructed or saved. The head, per-frame gate and derivatives are native.
    double* p = nullptr;
    LFG1_CUDA_CHECK(cudaMalloc(&p,layout.total*sizeof(double)));
    LFG1_CUDA_CHECK(cudaMemcpy(p+layout.desc,weights.data(),weights.size()*sizeof(double),cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemcpy(model.d_table,table.data(),table.size()*sizeof(double),cudaMemcpyHostToDevice));
    model.eval_mirap<double>(b,p,false,true);
    const auto q = fetch(reinterpret_cast<const double*>(model.d_mirap_q),dim*b.N);
    model.eval_mirap<double>(b,p,true,false);
    const auto e = fetch(model.d_E,b.B), force = fetch(model.d_F,3*b.N), w = fetch(model.d_W6,6*b.B);
    LFG1_CUDA_CHECK(cudaFree(p));

    // Compare every standardized feature and every Cartesian component. The
    // published text stores float-rounded sqrt(2) on off-diagonal Gram entries.
    constexpr int ij[] = {0,4,8,1,2,5};
    std::ifstream descriptors(root+"/descriptors.tsv");
    std::ifstream gates;
    Values alpha(medium ? 8*b.B : 0);
    if (medium) {
        gates.open(root+"/alpha.tsv");
        constexpr size_t stride = mirap::fitting::merged_size<true>;
        LFG1_CUDA_CHECK(cudaMemcpy2D(alpha.data(),8*sizeof(double),model.d_mirap_merged+48,
                                    stride*sizeof(double),8*sizeof(double),b.B,cudaMemcpyDeviceToHost));
    }
    bool passed = true;
    int atom = 0;
    Error gate;
    // All 70 features involving l=4 (134,224,244,334,444,diag4,diag134)
    // must vary across the synthetic environments; offsets follow the export.
    Values lo(medium ? dim : 0,INFINITY), hi(medium ? dim : 0,-INFINITY);
    for (int i=0; i<b.B; ++i) {
        const Frame& f = frames[i];
        Error eq, ee, ef, ew;
        if (medium) {
            for (int k=0; k<8; ++k) {
                double ref;
                require(bool(gates >> ref), "missing reference gate");
                gate.add(alpha[8*i+k],ref,1e-12,1e-12);
            }
        }
        double energy = e[i] + f.E_zbl;
        for (int j=0; j<f.n; ++j, ++atom) {
            energy += vocab.e0[f.sp[j]];
            for (int k=0; k<dim; ++k) {
                double ref;
                require(bool(descriptors >> ref), "missing MDAPY descriptor");
                const auto& stats = vocab.mirap_stats;
                double z = (q[dim*atom+k]-stats[k])*stats[dim+k];
                eq.add(z,ref,1e-8,3e-8);
                if (medium) {
                    lo[k] = std::min(lo[k],z);
                    hi[k] = std::max(hi[k],z);
                }
            }
            for (int k=0; k<3; ++k)
                ef.add(force[3*atom+k]+f.F_zbl[3*j+k],f.F[3*j+k],1e-6,1e-7);
        }
        ee.add(energy/f.n,f.E/f.n,1e-7,1e-8);
        for (int k=0; k<6; ++k)
            ew.add(w[6*i+k]+f.W_zbl[k],f.S[ij[k]]*f.vol,2e-6,1e-7);
        const bool ok = eq.ok && ee.ok && ef.ok && ew.ok;
        std::printf("case=%d n=%d q=%.10g e_per_atom=%.10g f=%.10g dE_dstrain=%.10g %s\n",
                    i,f.n,eq.peak,ee.peak,ef.peak,ew.peak,ok ? "PASS" : "FAIL");
        passed &= ok;
    }
    require(atom==41 && (descriptors >> std::ws).eof(), "incomplete public comparison");
    if (medium) {
        double min_span = INFINITY;
        int active = 0;
        for (int k=0; k<dim; ++k) {
            if ((229<=k && k<245) || (265<=k && k<285) || (297<=k && k<319) ||
                (343<=k && k<349) || (385<=k && k<391)) {
                min_span = std::min(min_span,hi[k]-lo[k]);
                active += hi[k]-lo[k]>1e-8;
            }
        }
        std::printf("MIRAP-M D=%d l4_active=%d min_span=%.10g gate_max=%.10g\n",
                    dim,active,min_span,gate.peak);
        require(gate.ok && (gates >> std::ws).eof(), "MIRAP-M composition gate mismatch");
        require(active==70, "inactive l=4 feature");
    }
    require(passed, "MIRAP external parity failed");
    std::printf("mirap_public PASS frames=%d atoms=%d species=%d\n",b.B,b.N,vocab.S);
}
} // namespace

int main(int argc, char** argv) try {
    require(argc==2 || (argc==3 && (std::string(argv[2])=="M" || std::string(argv[2])=="S")),
            "usage: mirap_public PRIVATE_DIR [S|M]");
    check(argv[1],argc==3 && std::string(argv[2])=="M");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"mirap_public: %s\n",e.what());
    return 1;
}
