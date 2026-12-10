# LoupGYM fine-tuning engine (design)

Internals of the pure-CUDA fine-tuning backend (`loupgym finetune --backend cuda`, the default). The user-facing
options are in [Fine-tuning foundation models](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/loupgym/finetune.md).

`libloupmd_ft.so` (`src/train/mace_ft/`) works directly on `LOUPC001` `.loup` bundles:

1. **Unfolded `.loup` loader and writer (`mace_ft_bundle.cuh`).** Reads all weights, spline radial tables, ZBL
   parameters, `PolarLR` parameters and product kernel sources straight into GPU memory without PyTorch, and writes
   the best EMA weights back to `finetuned.loup`.
2. **Exact two-phase force double-backprop (`mace_ft_train.cu`, `mace_ft_gconv.cuh`, `mace_ft_kernels.cuh`).**
   - Pass 1 (forward, `t = 0..L-1`): node embeddings, spherical harmonics (`sh16`), radial splines, Clebsch-Gordan
     convolutions, symmetric products, readouts, ZBL and, where present, `PolarLR`.
   - Pass 2 (first backward, `t = L-1..0`): exact atomic forces `F = -dE/dR`, including the `PolarLR` forces `F_lr`
     and `dh_lr`.
   - Phase 3a (reverse of pass 2, `t = 0..L-1`): propagates the force-loss tangents (`bar_F -> bar_edge_dvec ->
     tan_*`) with the exact `sh16_jvp` and second-order layer, gate and readout kernels, accumulating the
     force-loss weight gradients.
   - Phase 3b (reverse of pass 1, `t = L-1..0`): propagates the energy-loss adjoints (`bar_E`) and `bar_E * dh_lr`
     back through the trunk, accumulating `d(L_E + L_F)/dW`.
3. **Dual-number product Hessian-vector products (`mace_ft_prod_jit.cuh`).** Each layer's stored `L<t>.prod_src`
   kernel is lifted to `Dual{val, dot}` arithmetic by NVRTC (`loup::jit::build`, cached on disk), which gives exact
   forward-over-reverse Hessian-vector products for every product signature of the foundation models.
4. **Scale-invariant GPU AdamW, anchor and EMA (`mace_ft_kernels.cuh`).**
   - Each parameter tensor's learning rate and gradient-norm contribution are scaled by its initial RMS weight scale
     (`rms / 0.1` when `rms < 0.1`), compensating for the constant folding of `1 / (avg_num_neighbors * sqrt(C))`
     in `.loup` weights.
   - An L2 anchor towards the pretrained weights (`anchor_weight`) limits forgetting; the global gradient norm is
     clipped (`max_grad_norm`, 10); the EMA decay is `min(ema_decay_cap, (1 + t) / (10 + t))` with cap 0.985.
5. **Active-head E0 alignment and two-stage schedule.** Per-species atomic energy offsets are fitted by least squares
   on the training split before and after training (`e0_fit`: `counts`, or `fractions` with a truncated SVD). The
   replay references are shifted by the same offsets. The learning rate has linear warm-up and cosine decay, and the
   energy weight is raised by `energy_tail_boost` after `tail_start` of the epochs.
6. **Stress loss.** The virial `sigma = (1/V) sum_e sym(dE/dv_e x v_e)` (ASE sign, eV/A^3, ZBL included) comes from the
   force pass's edge derivatives; its adjoint enters phase 3a as `bar_edge_dvec += bar_W v_e`. Frames without a stress
   label (or without a cell) add nothing. Long-range (`PolarLR`) models refuse a stress loss.
7. **Optimisers.** The scale-invariant AdamW (`optimizer="adamw"`) or blocked SOAP (`optimizer="soap"`). SOAP keeps one
   Kronecker eigenbasis pair per weight block: each e3nn degree is its own tensor, species-stacked tensors and the
   per-path rows of the linear layers get a block each. Sides longer than `soap_max_dim` (128) are split into tiles
   (`soap_split` 1) and each tile is rotated, so a block-diagonal Kronecker preconditioner results. The bases are
   refreshed every `soap_every` steps. Embeddings, readouts and blocks with a side below `min_soap_side` (4) use a
   cautious AMSGrad-Adam. The kernels are those of the Loup-T student trainer (`src/train/lrsk/lrsk_full_soap.cuh`).
   The CUDA AdamW has fixed constants (betas 0.9 and 0.999, eps 1e-8, weight decay 1e-6).
8. **Parity verification.** After `finetuned.loup` is saved, the first three test frames are evaluated with
   `libloupmd.so` (`LoupEngine`) and compared with the trainer: energy, force and, for periodic frames where the
   trainer supports stress, stress. The gate thresholds are in [the user page](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/loupgym/finetune.md).

The PyTorch backend (`--backend pytorch`) uses mace-torch's modules and the optimisers of `loupgym.finetune.optim`;
it is not described here.
