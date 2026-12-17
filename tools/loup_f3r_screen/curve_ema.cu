// SPDX-License-Identifier: GPL-2.0-only
// Read-only checkpoint conversion with the matching LoupGYM restart reader.
// Takes the exact original training arguments; no gradient or parameter update.
#include "batch.cuh"
#include "restart.cuh"
#include <cinttypes>

int main(int argc, char** argv) {
    try {
        using namespace gym;
        Options o(argc, argv);
        Dataset data;
        data.read(o.train, true, o.sampling, o.threads);
        f3r::Config c;
        c.variant = o.arm;
        c.heads = data.vocab.head_names;
        c.species = data.vocab.sp_z;
        prepare(data, o, c.cutoff);
        c.e0 = data.vocab.e0;
        f3r::Layout layout(c);
        auto signature = recipe(o, data, c, layout);
        Optimizer opt(layout, o);
        Sampler draw(data, o.sampling, o.draw_seed);
        const auto token = o.state.find("{step}");
        require(o.save_every > 0 && token != std::string::npos, "missing periodic snapshots");
        const int steps = (1 + (draw.count-1)/o.sampling.batch) * o.epochs;
        for (int step = o.save_every; step <= steps; step += o.save_every) {
            auto path = o.state;
            path.replace(token, 6, std::to_string(step));
            Progress p;
            Restart(path, true, signature, p, draw, opt);
            require(p.step == step && std::isfinite(p.loss), "wrong progress or loss");
            auto out = "ema-" + std::to_string(step) + ".f3r";
            require(!std::ifstream(out).good(), "checkpoint exists: " + out);
            opt.export_ema(c, out);
            std::printf("[Saved] step=%d seconds=%.17g loss_sum=%.17g frames=%" PRIu64
                        " atoms=%" PRIu64 " edges=%" PRIu64 " hash=%016" PRIx64 "\n",
                        p.step, p.seconds, p.loss, p.structures, p.atoms, p.edges, draw.hash());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
