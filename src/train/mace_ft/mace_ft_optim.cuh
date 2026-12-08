#pragma once
// Optimizer state of the CUDA fine-tune trainer: the stored configuration (AdamW today; the SOAP block engine joins
// it with mace_ft_soap.cuh).
#include "mace_ft_opt_config.h"

namespace loup_ft {

enum OptKind { OPT_ADAMW = 0, OPT_ADAM = 1, OPT_SOAP = 2 };

// The defaults are the constants optimizer_step used before the options existed.
inline MaceFtOptConfig default_opt_config() {
    MaceFtOptConfig c{};
    c.kind = OPT_ADAMW;
    c.beta1 = 0.9f; c.beta2 = 0.999f; c.eps = 1e-8f; c.weight_decay = 1e-6f;
    c.soap_beta1 = 0.95; c.soap_beta2 = 0.95; c.soap_eps = 1e-8; c.muon_lr_mult = 1.0; c.jacobi_tol = 1e-7;
    c.soap_every = 10; c.soap_f64 = 1; c.soap_jacobi = 0; c.soap_max_dim = 0; c.jacobi_sweeps = 30;
    return c;
}

struct OptimFT {
    MaceFtOptConfig cfg = default_opt_config();
};

}  // namespace loup_ft
