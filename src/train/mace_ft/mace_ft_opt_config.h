#pragma once
/* Optimizer options of the CUDA fine-tune library, plain C layout: mirrored by ctypes in loupgym/finetune/cuda_backend.py
   (same field order). Kept apart from mace_ft_optim.cuh so the SOAP header can include it without a cycle. */
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int kind;                 /* 0 adamw (default), 1 adam, 2 soap */
    float beta1, beta2, eps, weight_decay;   /* adamw/adam; soap: Adam part (weight_decay unused) */
    int amsgrad;              /* soap Adam part only */
    int cautious;             /* soap Adam part: 0 off, 1 on ("adam" or "all") */
    double soap_beta1, soap_beta2, soap_eps, muon_lr_mult, jacobi_tol;
    int soap_every, soap_f64, soap_jacobi, soap_max_dim, jacobi_sweeps;
} MaceFtOptConfig;

/* Call before the first step; returns -1 and sets the last error on a bad value. */
int mace_ft_set_optimizer(void* h, const MaceFtOptConfig* cfg);

#ifdef __cplusplus
}
#endif
