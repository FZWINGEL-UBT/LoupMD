# FACTO-S reconstruction: T24 online loss and frozen TRAIN tails

**The logged losses require extreme values entering the objective. The frozen checkpoints do not reproduce that scale on this panel.** This is a post hoc diagnostic of [the original C runs](FACTO_T24.md), not a new fit, an attribution to specific examples, a DEV comparison, a parity waiver or an extrapolation guarantee. All 96 geometries were in TRAIN in every epoch for each seed.

## What the log establishes

At `7e80c7090b`, `loup_f_train.cu:3883–3901,3979–3983` resets a double accumulator every epoch and reports its value divided by the number of presentations, not the number of updates. `loup_f_model.cuh:3973–4080,5125–5143` scores live parameters **before** the step; validation uses a separate EMA. With the signed C switches the objective is

\[
 L=\frac1D\sum_i w_i\left[(\Delta E_i/N_i)^2+\frac{20}{36}\sum_{a,k}\Delta F_{iak}^2+\frac{100}{6}\sum_{j=1}^6(\Delta W_{ij}/V_i)^2\right],\qquad D=1{,}048{,}576.
\]

`force-sites=12` fixes a denominator; it does not sample 12 sites. The six symmetric stress components count once each. The same uploader subtracts the analytic core and E0 from the appropriate targets; the uploaded reference virial is stress times volume minus core virial. The [TRAIN census](../../tools/loup_f3r_data/mirap_capacity.cpp) checks positive weights, all three label types and positive volume. Parent exclusions affect the draw, not the denominator. Gradient clipping at norm 1 and SOAP step audits do not cap or measure residuals.

Let $r$ be the largest absolute numerical residual over all scored scalar entries, in their respective native units (eV/atom, eV/Å, eV/Å³). Positivity gives $r\ge\sqrt{LD/(101\sum w_i+(20/12)\sum N_iw_i)}$ up to floating-point rounding. Join [the epoch rows](facto_e24.csv) with `rotate_uptake.csv` (`71d48f6ea76f18811e5386ef8e8f8dbdd932ea8e89c751911fada337de6dab61`), grouping mode T by seed and epoch and summing `sum_w` and `sum_nw`. Bounds below are rounded down; they do **not** isolate force, energy or stress.

| Seed | Epochs with loss > 1,000 | Peak epoch | Lower bound at peak / E24 | Largest 6 Å batch (epoch) | Peak-loss epoch's largest batch |
|---|---:|---:|---:|---:|---:|
| 42 | 19 | 12 | 4,337 / 385.6 | 171,862 (1) | 164,718 |
| 43 | 20 | 17 | 2,491 / 12.84 | 172,578 (3) | 161,496 |
| 44 | 20 | 9 | 7,396 / 6.13 | 178,412 (19) | 158,892 |

Batch sizes here are directed edge counts. The largest batches and largest losses occur in different epochs. [M](MEDIUM_T24.md) used the same ordering and objective but a different model and core; no M epoch loss exceeded 16. The records do not separate live residuals by term, site, batch or time within an epoch. They cannot distinguish rare transients, broader instability or a faulty input to the loss. There is no fixed-parameter TRAIN evaluation in the original logs.

## Frozen geometry selection

Use the signed MatPES TRAIN block in native order (`000f5bd30eb5454905b49857f3c0f1196c6b6976c576952f7f60d49cb6900e95`). It contains both global maxima in the signed 6 Å census (`298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03`). No labels, predictions or DEV rows enter selection. Break ties by ascending TRAIN ordinal. From 315,276 frames take the union of the top 96 by $N^2/V$, top 512 by $N/V$, and top 128 unary by $N/V$ (562 distinct). Build the directed periodic list using the native image bounds with $10^{-18}<r^2<36$, including nonzero self-images. Use the [reconstruction's envelope](../../tools/loup_f_gate1/facto_geometry.cuh) $\chi$ from [Liu et al., §2.1](https://arxiv.org/abs/2611.03276v2).

* **A:** top 16 by total edges, then top 16 remaining by maximum site degree. This reaches both global maxima, 21,020 and 226, on different frames.
* **B:** next 16 by maximum site $\sum_j\chi(r_{ij})$, then 16 remaining unary by maximum contribution from one neighbor species. The latter is the full sum for unary cells. These are geometric proxies, not learned attention values or guaranteed global envelope extrema.
* **C:** for every other row of A then B (start at zero), take a distinct parent outside the shortlist and tail parents from the middle two density quartiles. Minimize absolute differences in site count, then number of species, then smaller site count and arity; within that bucket minimize distance to median density then ordinal. Size matching is imperfect.

A/B/C contain 2,014/2,636/908 atoms from 7/5/32 parents, respectively; the panels are not independent population samples. Their site-maximum envelope sums span 43.93–51.89 / 41.10–46.39 / 9.70–17.05. Each frozen ordinal occurs in the first 24 epochs of each signed `T-{42,43,44}.bin` stream. The inputs are deliberately concentrated, not natural-frequency averages.

## Frozen terminal EMA audit

Original signed F `7e80c7090b` and M `3d548451a9` sm89 packages, each model's own C terminal after 98,304 updates, verified byte-identical to epoch 24. One freshly guarded RTX 4000 Ada group, exact [loader](../../tools/loup_f3r_screen/facto_loader.py) before and inside, exit 0. For each seed and 32-frame panel, `loup_f_train --load-ckpt CKPT --valid-head matpes=PANEL` is **evaluation only** despite the label “Valid”; `loup_f_forces CKPT matpes PANEL --energy-residuals NEW.csv` records individual signed residuals. Below: RMSE in meV/atom, meV/Å, meV/Å³; each cell is **F / M**.

| Panel | Seed | Energy | Force | Stress |
|---|---:|---:|---:|---:|
| A | 42 | 169.27 / 67.03 | 511.66 / 758.27 | 18.388 / 24.605 |
| A | 43 | 150.93 / 172.51 | 524.63 / 783.63 | 14.294 / 21.425 |
| A | 44 | 176.64 / 71.10 | 524.67 / 751.40 | 15.851 / 23.634 |
| B | 42 | 188.71 / 100.59 | 516.13 / 718.33 | 22.604 / 32.766 |
| B | 43 | 165.99 / 194.32 | 521.30 / 741.04 | 19.764 / 27.385 |
| B | 44 | 194.25 / 99.32 | 522.76 / 716.98 | 22.781 / 25.216 |
| C | 42 | 84.50 / 75.93 | 151.02 / 213.13 | 6.871 / 6.650 |
| C | 43 | 72.96 / 80.07 | 149.79 / 201.00 | 6.984 / 5.988 |
| C | 44 | 80.54 / 79.05 | 154.70 / 210.04 | 7.356 / 6.058 |

The largest absolute F/M energy error was 0.4282/0.3685 eV/atom (rounded up), force-component error 2.6700/4.5791 eV/Å. No force error exceeded 10 eV/Å. The panel's raw force and stress label magnitudes stayed below 19.52 eV/Å and 1.00 eV/Å³. F's largest cohort stress RMSE bounds every component by $\sqrt{192}\times0.022782<0.316$ eV/Å³. This does not certify label correctness outside the sample.

For every endpoint run `loup_f_md --mode eval --ckpt CKPT --head matpes --xyz PANEL --frame I` at the prespecified maximum degree A[16], maximum selected envelope sum A[17] and control C[0] (zero-based). Absolute F/M probe-error maxima: 0.0431/0.0680 eV/atom, 0.3440/0.5408 eV/Å and 0.0269/0.0517 eV/Å³ (rounded up). These single-frame MD calls and 32-frame CSV calls do **not** have the same packing. Across the same 540 matched force components per family, MD versus CSV RMS was 2.004/0.4624 × 10⁻⁶ eV/Å, maximum 1.301 × 10⁻⁵ / 2.861 × 10⁻⁶. This is a discrepancy report, not a substitute for the [held parity gate](FACTO_GAP.md).

The dense samples are harder than the controls for both models, but the live-loss scale is absent here. Scalar neighbor sums and nonlinear tensor feedback can amplify coherent inputs; this is a hypothesis, not a demonstrated cause. No training residual, optimizer state, ranking or threshold was changed.

Private `loup-f3r-kernel/facto48-tail` SHA-256 receipts (no raw panels exported): selector `80e1c0f9f3ed5a2d6309052ad1010197e55718bdd0bc11bc44f4f8ddae059842`, frozen manifest `3cd22c5f63dd985697d5b5fdca1e1bba64eba98f347881b280ef8895675694ae`, guard `0570d4df78743bc2a720d4bd0936b035a4ebed16a54c04ea9c900d89ee7090f7`, terminal receipt `8ea1af809b6a71695225caf549d9b1edc3805fa8249a67195d1877b1f1272fa6`.
