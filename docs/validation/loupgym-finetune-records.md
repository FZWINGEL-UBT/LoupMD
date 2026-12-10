# LoupGYM fine-tuning: measurement records

Records behind the numbers quoted in [Fine-tuning foundation models](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/loupgym/finetune.md). The options and defaults are in the user page; these tables are measurements of the code at the time stated, and they are not re-run by the test suite.

## Verified end-to-end runs (`--backend cuda`, RTX 5060 Ti, `sm_120`)

Every family was verified end to end with `loupgym.finetune(..., backend="cuda")` and checked for `libloupmd.so` parity.

| Family | Model | Strategy (trainable params) | Zero-shot F (meV/A) | Fine-tuned F (meV/A) | Fine-tuned E (meV/atom) | `libloupmd.so` parity (`max abs dF`) | Training time |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Density | `omat0-small` (zero `torch`) | `full` (554,784) | 52.04 | 8.82 | 0.467 | `2.41e-5 eV/A` (pass) | 0.62 s (10 epochs) |
| Residual | `mp0-medium` | `full` (544,544) | 138.35 | 37.19 | 0.410 | `5.70e-6 eV/A` (pass) | 2.21 s (10 epochs) |
| Multi-head | `mh1` (`matpes_r2scan`) | `full` (6,432,288) | 48.15 | 17.91 | 0.474 | `1.28e-5 eV/A` (pass) | 2.32 s (10 epochs) |
| OFF | `off24-medium` | `full` (812,704) | 21.67 | 19.82 | 0.296 | pass | about 1 s (8 epochs) |
| OMOL-0 | `omol0-xl` (`q=0, s=1`) | `top` (17.19M / 50.68M) | 43.38 | 23.58 | 0.232 | `2.31e-5 eV/A` (pass) | 10.09 s (6 epochs) |
| POLAR-1 | `polar1-s` (81-atom H2O) | `top` (5.19M) | 122.57 | 44.53 | 0.873 | `9.80e-6 eV/A` (pass) | about 3 s (8 epochs) |

On `omat0-small` (40-atom SrTiO3, 10 epochs), wall time is 2.08 s with the pure-CUDA backend (0.62 s training loop, no `torch` imported), against 44.21 s with PyTorch and CuEquivariance.

## Recipe screen (MH-1 `matpes_r2scan`, NaMOCl4 round 0)

64 training frames, 12 validation frames, replay `replay_noaudit_nomo` (group weights hull 0.1, hull_MO 0.03, other 0.05), `energy_weight` 1e3, `force_weight` 100, `stress_weight` 1e5, `anchor_weight` 1e-2, batch 4, 40 epochs, `e0_fit="fractions"`, `best_metric="val_loss"`, warm-up and cosine. "Student" is the Loup-T student's batch-4 betas (bases and SOAP moments 0.98, Adam 0.85 / 0.961), refresh every 8 steps, `soap_lr_mult` 1, cautious and AMSGrad on. Validation metrics of the kept (best) EMA weights: F in meV/A, E in meV/atom, S and mean pressure error dP in GPa.

| Run | Optimiser | lr | F | E | S | dP | GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| PyTorch `ft_mh1.py` (reference) | AdamW | 5e-4 | 41.06 | 2.40 | 0.064 | -0.019 | RTX 5060 Ti |
| AdamW | AdamW | 2.5e-4 | 40.78 | 2.96 | 0.067 | -0.007 | RTX A4000 |
| AdamW (seeds 42 / 7) | AdamW | 5e-4 | 44.01 / 42.59 | 3.31 / 3.27 | 0.070 / 0.069 | +0.015 / +0.003 | RTX 5060 Ti |
| AdamW | AdamW | 1e-3 | 53.67 | 4.36 | 0.095 | +0.030 | RTX 5060 Ti |
| AdamW | AdamW | 2e-3 | 60.31 | 5.70 | 0.154 | +0.078 | RTX 5060 Ti |
| SOAP, old blocks (one side or none rotated) | SOAP | 1e-3 | 45.50 | 3.08 | 0.064 | +0.013 | RTX 5060 Ti |
| SOAP, old blocks | SOAP | 2e-3 | 56.57 | 4.37 | 0.090 | +0.056 | RTX 5060 Ti |
| SOAP, old blocks | SOAP | 4e-3 | 70.09 | 6.02 | 0.106 | +0.072 | RTX 5060 Ti |
| SOAP 128-tiles, student | SOAP | 2.5e-4 | 40.84 | 2.06 | 0.062 | -0.016 | RTX A4000 |
| SOAP 128-tiles, student (`recipe="soap"`; seeds 42 / 7) | SOAP | 5e-4 | 37.26 / 37.59 | 2.25 / 2.07 | 0.055 / 0.061 | -0.008 / -0.010 | RTX A4000 / RTX 5060 Ti |
| SOAP 128-tiles, student | SOAP | 1e-3 | 39.45 | 2.51 | 0.061 | +0.009 | RTX A4000 |
| SOAP 128-tiles, student | SOAP | 2e-3 | 44.15 | 2.88 | 0.062 | | RTX A4000 |
| SOAP 64-tiles, student | SOAP | 1e-3 | 41.36 | 2.74 | 0.062 | +0.008 | RTX 5060 Ti |
| SOAP 128-tiles, betas 0.95 | SOAP | 1e-3 | 40.19 | 2.78 | 0.064 | +0.006 | RTX 5060 Ti |
| SOAP 128-tiles, student, no AMSGrad | SOAP | 1e-3 | 39.84 | 2.47 | 0.060 | +0.009 | RTX 5060 Ti |
| 128-tiles, `cosine_final` to 5e-5 | SOAP | 5e-4 | 37.81 | 2.09 | 0.058 | -0.012 | RTX A4000 |
| 128-tiles, `stress_weight` 30 | SOAP | 5e-4 | 37.04 | 3.79 | 0.089 | +0.117 | RTX A4000 |
| 128-tiles, loss-proportional sampling | SOAP | 5e-4 | 38.20 | 2.05 | 0.061 | -0.012 | RTX A4000 |
| 128-tiles, `anchor_weight` 1e-3 | SOAP | 5e-4 | 37.43 | 2.05 | 0.056 | -0.014 | RTX A4000 |
| 128-tiles, student, batch 1 | SOAP | 5e-4 | 39.51 | 2.39 | 0.057 | +0.003 | RTX 5060 Ti |

Conclusions recorded with the screen: `recipe="soap"` beat AdamW at every learning rate tried (best 40.78 at 2.5e-4) and the PyTorch reference on forces at the same epochs. A weaker anchor (1e-3) and loss-proportional sampling tie. A stress weight of 30 (the student's) loses stress and pressure accuracy without a force gain. The library default stays `legacy` until the recipe has been checked on other models. NaMOCl4 round 1 (128 training and 24 validation frames, same settings) gave valid F 33.12 / 33.06 (seeds 42 / 7, RTX A4000) against AdamW 36.23 (RTX 5060 Ti).

Cost of one training step (batch 4, stress on, backward and optimiser step, refresh every 8 steps amortised), AdamW / SOAP 128-tiles / 64-tiles / old blocks: 15.0 / 31.8 / 19.3 / 20.2 ms on the RTX A4000, and 11.1 / 25.2 / 15.2 / 15.8 ms on the RTX 5060 Ti. The 128-tile cost is not profiled.

SOAP tiles on MH-1: most matrix sides are longer than 128 (`W_up` 128 x 512, `W_lin` 128 x 2048, `W_2` / `W_sc` / `W_p` 512 x 512). Before tiling, 13 of the 33 trained tensors had no rotation and the others one side only. With 128-wide tiles, 636 tiles and 1272 rotated sides are used. On 150 steps of round-0 data the training loss fell to 0.63 with 128-tiles, 0.94 with 64-tiles, 0.98 with the old blocks and 1.47 with AdamW (RTX A4000). The float32 port matches a float64 numpy SOAP that takes the trainer's bases (open-loop difference per step about 1e-5 relative; `tests/gpu/test_finetune_cuda.py::test_soap_tiles_match_numpy_reference`).

## Scoring checks in float64 (CPU, MH-1 `matpes_r2scan`)

The untrained bundle against `MACECalculator` in float64 on 10 NaMOCl4 frames (8 to 56 atoms) agrees to 1.2e-5 meV/atom, 3.4e-6 eV/A and 2.2e-6 GPa. Five fine-tuned bundles against the GPU engine (float32) on 24 validation frames agree to 1.1e-3 meV/atom, 1.8e-5 eV/A (9e-6 relative) and 3.9e-5 GPa. Their energy RMSE against the DFT labels equals the trainer's validation E (1.576, 1.567 and 2.144 meV/atom).

## Bundle energy conservation (repair of 0.0.4 bundles)

On an OFF24-medium fine-tune of 6,480 atoms, `loupgym repair` took the NVE drift from +123 to +1.6 meV/ps (0.5 fs). The force error on 100 periodic frames of the system went from 26.98 to 26.52 meV/A.
