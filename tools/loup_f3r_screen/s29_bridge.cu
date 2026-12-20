// SPDX-License-Identifier: GPL-2.0-only
// Replay the first T24 packed batch in its original mixed-head order.
// A C++-only build admits data without creating a CUDA context. The CUDA
// build compares native default loss / gradient / SOAP update, not speed.
#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>
#ifdef __CUDACC__
#include "loup_f_model.cuh"
#else
#include "common/extxyz_dataset.hpp"
#endif
using namespace loup_f_g1;

int main(int argc, char **argv) {
#ifdef __CUDACC__
    if (argc != 3) return 1;
    LoupFModel<float> model;
    std::string err;
    if (!model.load_ckpt(argv[1], &err)) { std::cerr << err; return 2; }
    Vocab &vocab = model.vocab;
#else
    if (argc != 1) return 1;
    Vocab vocab;
    std::ifstream species("vocab.txt");
    for (int z; species >> z;) vocab.get_or_add_z(z);
    vocab.get_or_add_head("matpes");
    vocab.get_or_add_head("omat24");
    std::string err;
#endif
    assert(vocab.S == 83 && vocab.n_heads == 2);
    std::vector<Frame> rows[2];
    for (int h = 0; h < 2; ++h) {
        std::string head = h ? "omat24" : "matpes";
        assert(vocab.head_names[h] == head);
        if (!read_extxyz_checked(head + ".xyz", vocab, head, 1., false, rows[h], &err)) {
            std::cerr << err; return 3;
        }
        assert(!rows[h].empty());
    }
    std::ifstream order("order.txt");
    uint64_t hash = 14695981039346656037ULL;
    size_t cursor[2] = {};
    std::vector<const Frame*> chunk;
    chunk.reserve(256);
    int atoms = 0;
#ifdef __CUDACC__
    const auto &cfg = model.cfg;
    ZblTable core(cfg.zbl_on, vocab);
#endif
    for (int ordinal; order >> ordinal;) {
        assert(ordinal >= 0 && ordinal < 5000000);
        int h = int(ordinal >= 315276);
        Frame &f = rows[h].at(cursor[h]++);
        double weight;
        if (!(order >> weight)) return 3;
        assert(f.head_id == h && f.weight == weight && weight > 0. && f.has_E && f.has_F && f.has_S);
        atoms += f.n;
        hash = (hash ^ uint64_t(ordinal)) * 1099511628211ULL;
#ifdef __CUDACC__
        prepare_frame(f, cfg.rc1, cfg.rc2, 0, cfg.p_dim > 0, core);
#endif
        chunk.push_back(&f);
    }
    assert(order.eof() && chunk.size() == 256 && cursor[0] == rows[0].size() && cursor[1] == rows[1].size());
    std::cout << "[Batch] " << cursor[0] << ' ' << cursor[1] << ' ' << atoms << ' ' << std::hex << hash << std::dec << '\n';
#ifdef __CUDACC__
    // One exact historical update, including the initial warmup and schedule horizon.
    const double n = 24 * 4096;
    const double lr = (.0001 + (.003 - .0001)*.5*(1.+std::cos(3.141592653589793*(1./n)))) / (.05*n);
    DevBatch<float> batch;
    batch.upload(chunk, vocab);
    std::vector<float> grad(cfg.off.total);
    std::ofstream out(std::string(argv[2]) + ".bin", std::ios::binary);
    for (int rep = 0; rep < 4; ++rep) {
        if (rep && !model.load_ckpt(argv[1], &err)) { std::cerr << err; return 4; }
        model.force_sites = 12;
        LoupFSoapOptimizer<float> soap;
        soap.cfg.soap_b1 = soap.cfg.soap_b2 = .995;
        soap.cfg.ema_decay = .98;
        soap.cfg.soap_lr_mult = 1.5;
        soap.cfg.soap_refresh = 32;
        soap.cfg.soap_wd = 0.;
        soap.cfg.soap_center = soap.cfg.soap_audit = true;
        assert(soap.cfg.grad_clip == 1.);
        model.register_optimizer(soap);
        const auto prefix = std::string(argv[2]) + "-" + std::to_string(rep);
        if (!rep && !model.save_ckpt(prefix + ".zero")) return 5;
        model.forward_backward_loss_async(batch, 1.f, 20.f, 100.f);
        double loss;
        LFG1_CUDA_CHECK(cudaMemcpy(&loss, model.d_loss, sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(grad.data(), model.d_gP, grad.size()*sizeof(float), cudaMemcpyDeviceToHost));
        assert(std::isfinite(loss));
        out.write(reinterpret_cast<const char*>(&loss), sizeof(double));
        out.write(reinterpret_cast<const char*>(grad.data()), grad.size()*sizeof(float));
        soap.step(lr, 1);
        if (!model.save_ckpt(prefix + ".step")) return 6;
        std::cout << "[Step] " << rep << ' ' << std::setprecision(17) << loss << ' ' << lr << ' ' << grad.size() << '\n';
    }
    out.close();
    if (!out) return 7;
#endif
}
