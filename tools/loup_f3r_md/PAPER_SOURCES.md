# Loup-F3R numerical conventions and sources

| Source | Use and departures |
| --- | --- |
| Varshalovich, Moskalev & Khersonskii, *Quantum Theory of Angular Momentum* (1988), ch. 8, [DOI](https://doi.org/10.1142/0270) | Clebsch–Gordan coefficients from the factorial sum. Transform both inputs by the conjugate real basis and the output by the real basis; take the imaginary coefficient for odd degree sums. This preserves axial paths absent in a Gaunt product. |
| Passaro & Zitnick, [Reducing SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs](https://arxiv.org/abs/2302.03655), §3 | We use the equivalent laboratory-frame expansion, not moving-frame rotations. Two degree-four endpoints require bond harmonics up to eight, with all allowed inversion parities. No choice of transverse axis enters the result. |
| Batatia et al., [MACE](https://arxiv.org/abs/2206.07697), §3 | Higher-order local correlations. F3R uses independent left/right channel projections, learned coefficients for each ordered path, successive quadratic, cubic and quartic products, and a persistent density input. |
| de Boor, *A Practical Guide to Splines*, revised edition (2001), [DOI](https://doi.org/10.1007/978-1-4612-6333-3) | Uniform cardinal cubic basis with 24 optimized coordinates, four active per distance. The factored quintic cutoff is independent of the spline basis. |
| Ziegler, Biersack & Littmark, *The Stopping and Range of Ions in Matter* (1985) | Universal screened repulsion. The quadratic Taylor subtraction at `1.8 sqrt(r_cov,i r_cov,j)` is the Loup-F Gate 1 mode-2 convention, not a feature of bare ZBL. Reuse its covalent radii (H through Ac), near-join series and half-energy on each directed image. |

## Model conventions

- Components are in signed order `-l,…,+l`, negative sine, positive cosine, z polar. The real harmonics have unit squared norm within each degree. Sectors `l+5p` have inversion sign `(-1)^(l+p)`. A bounded scalar triple product of three learned vector density channels supplies a chiral seed; full Clebsch–Gordan products independently create opposite-parity paths even when that seed vanishes.
- Element embeddings start with additive covalent-radius, period and periodic-table group priors on the first three available channels. Lanthanides share group 3. All coordinates remain learnable. Ordered radial factors multiply distinct receiver and sender responses; each uses element plus method context. The first chemical-width even scalar channels also carry this context into the refinements.
- R1 has no neighbor-state communication. R2 passes only `0+`. R3–R6 use independent ordered angular operators. R4/R6 interpolate between learned path coefficient arrays using both endpoint scalar projections and the bond projection of their vector difference. R5/R6 use an additional learned product **before summation**, with each endpoint transformed by `I + Y_l Y_l^T` on every nonscalar sector. The even projector makes this a genuinely edge-dependent operation at both ends. Messages have independent raw and count-normalized channel maps, plus a smooth log-count input.
- Readouts after refinements 2, 4 and 6 sum signed `0+` features and smooth invariant norms. The method-specific reference energy and shifted ZBL are each added once. A model file holds the ordered vocabulary, shape, variant, fixed offsets and finite binary64 parameters; the engine takes the entire directed graph, including separate periodic images. Skin entries outside the cutoff contribute nothing. A zero or nonfinite separation produces nonfinite results, not a softened core.
- Strain stores `+dE/dF` for the deformation `x' = F x` in upper order `xx yy zz xy xz yz`, without a factor of two. Divide by positive cell volume for stress. In the mixed pass, the tangent of an edge is the receiver force seed minus the sender force seed plus the strain-seed matrix times the **image-inclusive** displacement. Differentiating the same local reverse over this tangent gives the parameter VJP. No coordinate differences are used to compute production forces or to train.

## Historical single-frame precision and kernel measurements

**Scope:** 17 December 2026, native CUDA 13.2, GCC 11.4, RTX 4000 Ada Generation (`sm_89`) unless noted, no other compute PID at preflight, FP32 features with FP64 input coordinates and output reductions. The full R6 checkpoints have 2,673,568 parameters and one or three optimizer updates. These are engineering checks, not accuracy, MD trajectory or training-throughput claims.

**Spline phase.** On `Si12O4.xyz` frame 0, MatPES head, 16 atoms and 764 directed entries including a 0.02 Å skin, six launches per checkpoint on leeloo gave these maximum absolute stress errors against FP64, in eV/Å³:

| Updates | Original `114488cf30` | FP64 phase `d94fbdde23` | With cache `3f17017fcc` |
| --- | ---: | ---: | ---: |
| 1 | 1.059–1.291e−7 | 1.702–4.157e−8 | 2.366–3.010e−8 |
| 3 | 1.019–1.176e−7 | 2.225–3.998e−8 | 1.998–3.402e−8 |

The limit remained `1e-7`. Replacing the parameters by FP32-rounded values while retaining FP64 arithmetic changed stress by at most `5.9e-17`. Computing the spline span, fractional coordinate, weights and slopes from the original FP64 displacement before narrowing fixed the systematic error. No change to weights, cutoff or core.

**Cost attribution.** On leto, `114488cf30`, three-step MatPES head, `valid-m.xyz` frame 3 (`mp-542605`, 32 Se, 852 edges, no skin), one warmup then three CUPTI traces gave mean kernel sums of 92.56 ms for E/F/strain and 136.41 ms for the mixed VJP. The joint product alone accounted for 56.17 and 89.62 ms respectively, including 26.95 and 54.82 ms in the reverse kernel. Replaying the joint and send reductions during reverse accounted for 17.71 and 21.42 ms. These are kernel activity sums, not the matched timings below.

**Measured cache change.** `3f17017fcc` retained each stage's unnormalized sum and effective count, not an edge-feature tape. It reconstructed the two endpoint projections in reverse. Additional scalar slots per atom: R1 zero; R2 `3 × 2 × rank`; R3–R6 `3 × 51 × rank`. At rank 24 that is 14,688 bytes in FP32 or 29,376 bytes with dual storage. The force and mixed graphs each lost six nodes in R5–R6, three in R2–R4, none in R1.

Leeloo, same 32-atom input and three-step weights. A = `d94fbdde23`, B = `3f17017fcc`. Independently rebuilt in both orders, fresh caches, paired graphs in one process per order. Each arm ran 16 A or 24 B evaluation-plus-VJP repetitions for ≥3.7 s, clocks sampled at 2,385 MHz after each order. CUDA events include gradient clearing, exclude transfers, neighbor construction and optimizer. Values are mean ms per graph over the two arms of each type.

| Order | E/F/strain A → B | Mixed VJP A → B |
| --- | ---: | ---: |
| ABBA | 94.859 → 76.261 | 139.039 → 116.046 |
| BAAB | 95.936 → 76.705 | 137.720 → 116.602 |

Maximum paired differences across orders: `1.78e-15` eV/atom, `2.55e-7` eV/Å force RMS, `7.00e-9` eV/Å³ stress, `8.75e-8` relative parameter-gradient L2. Additional parity controls used narrow initialized R1–R5 and the trained narrow R6; no speed claim for those controls.

**R5/R6 joint product.** For edge $e=(i,j)$, let $a_e=P_e A_i$, $b_e=P_e B_j$, and $w_e$ be the envelope, attention and radial product. Form $C=\sum_e w_e a_e b_e^T$ per receiver and rank, then apply the same ordered CG coefficients and path weights to $C$. Both projectors stay **inside** the edge sum. For $H=\partial L/\partial C$, the projected endpoint adjoints are $w_e H b_e$ and $w_e H^T a_e$; $a_e^T H b_e$ drives the scalar weight pullback. Reverse also differentiates both projectors. Mixed mode contracts the dual moment with the output adjoint over all magnetic orders before each path update.

At `147c62d50f`, four edges at a time shared a block. Neither the moment nor its adjoint persisted in global memory. The largest shared array was 2,950 scalar slots per block (47,200 bytes for dual FP64), independent of atoms, neighbors and rank. The two fixed CSR views of the 8,208 CG entries cost 141,332 bytes for the endpoint pullback and, only with mixed mode enabled, 132,372 more for the 260 path gradients. R1–R4 allocate neither view.

**Measured joint change.** Leeloo, same 32 Se atoms and three-step checkpoint, A = cache `3f17017fcc`, B = joint moment with the same cache. CUDA events around direct engine calls and their joint kernels, not captured graphs. No gradient clear, transfer, neighbor build or optimizer in these intervals. Each build order used a fresh cache and a single process for both arms. Per arm: alternate evaluation and mixed calls for ≥3.2 s, average the second half (8 A or 19 B pairs); 2,385–2,400 MHz. Mean ms per call, summing all three stages. Mixed joint reverse includes the path gradient kernel.

| Order | Call | Joint forward A → B | Joint reverse A → B | Whole call A → B |
| --- | --- | ---: | ---: | ---: |
| ABBA | E/F/strain | 15.448 → 0.652 | 27.800 → 1.145 | 75.452 → 36.994 |
| BAAB | E/F/strain | 15.463 → 0.655 | 27.751 → 1.148 | 75.466 → 36.975 |
| ABBA | Mixed VJP | 17.530 → 0.818 | 54.208 → 3.022 | 114.227 → 45.893 |
| BAAB | Mixed VJP | 17.655 → 0.820 | 54.158 → 3.025 | 114.387 → 45.872 |

Across both orders and the trained narrow and full R6 checkpoints, A vs B in FP64 differed by at most 5.19e−16 eV/Å force RMS. B vs its FP64 reference reached 6.57e−7 eV/Å force RMS and 2.41e−8 eV/Å³ maximum stress error. For fixed energy, force and strain residual seeds, the worst FP32 mixed block used 2.44% of its [error limit](CHECKS.md). These are single-frame results, not MD or optimizer speedups.

**R3–R6 angular send.** For each receiver and rank, form $M_s=\sum_{e=(i,j)} w_e g_{es} B_j Y_e^T$ with the same edge weights as above. The static bank has $g_{e0}=1$; R4 and R6 also have $g_{e1}$ equal to the original two-endpoint alignment gate. Contract each moment with its own path weights and ordered CG coefficients. For $H_s=\partial L/\partial M_s$, the sender and harmonic adjoints are $w_e g_{es} H_s Y_e$ and $w_e g_{es} H_s^T B_j$. The scalar $B_j^T H_s Y_e$ differentiates both the edge weight and gate. Count only the envelope times attention once per edge, independent of bank. At `ce0b95054c`, joint and send shared the same two CSR indexing schemes. Each block held one 50×81 moment or adjoint at a time (two successive 25×81 panels for dual FP64). Mixed reverse recomputed each moment for the path gradients.

**Measured send change.** Trillian, RTX A4000 (`sm_86`), A = integrated joint `147c62d50f`, B = angular moments, same three-step 32 Se input. Mean CUDA-event ms per captured graph, including gradient clear but excluding transfers, neighbor construction and optimizer. Independent builds and fresh caches in both orders, one process per order. Each arm ran 40 A or 64 B evaluation-plus-VJP repetitions for ≥3.34 s; clocks sampled at 1,905 and 1,875 MHz after the orders.

| Order | E/F/strain A → B | Mixed VJP A → B |
| --- | ---: | ---: |
| ABBA | 37.646 → 17.085 | 49.230 → 35.149 |
| BAAB | 36.953 → 17.272 | 49.974 → 35.661 |

Separate three-repeat CUPTI traces summed the send kernels across the three stages: E/F/strain 22.448 → 4.387 ms and mixed 20.689 → 7.549 ms. Mixed graphs gained three path-gradient nodes (165 → 168); evaluation stayed at 169. Across this frame and both asymmetric frame-0 MatPES (18 Li/Mn/O) and OMAT24 (16 Os/Pb/Ta) inputs for the trained narrow R3–R6 pilots, FP64 A vs B differed by at most 1.33e−15 eV/Å force RMS and 1.82e−16 eV/Å³ stress. B vs its own FP64 result reached 6.27e−7 eV/Å force RMS and 2.64e−8 eV/Å³ stress; no mixed parameter block used more than 0.75% of its [limit](CHECKS.md). No speed inference for other frames, checkpoints or hardware.

| Input | SHA-256 |
| --- | --- |
| `r6-full-1step.f3r` | `33cf836be3fdb849b6d96a1cfe8eab84bf6f9624470418a976471247540a9eaf` |
| `r6-full-3step.f3r` | `a19509a32b607a33e05e2539fd15c9c1756b1a25e81e7ae0c9e862c9b89fdb21` |
| `r6-smoke.f3r` | `93abcc3a6d10475baca074161fb2b35e3891254555d33844ae2aa77926bd944b` |
| `Si12O4.xyz` | `aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf` |
| `valid-m.xyz` | `41f7a03a5cb8a09b073e0d5fa47a71a231d2a8609790109dfe0c6d8b8bd6d739` |

## Packed training engine measurements

**Workload.** Trained `start32` checkpoints, first eight MatPES and first eight OMAT24 training frames in a disjoint CSR: 16 frames, 202 atoms, 7,628 directed edges. R6 rank 24 unless marked R1; R6 checkpoint SHA-256 `555cf1ba664d761b0d890d30c09936f160542a4143b392b5e10a376eec222a99`. Values are mean CUDA-event **ms per FP32 evaluation (energy, forces, strain) plus mixed parameter VJP**, including gradient clear. No data transfers, neighbor construction, optimizer or cold start. Paired captured graphs ran in one process per independent build order, fresh caches, ≥3 s per arm. Full trainer measurements are separate.

The first four changes were **isolated against `14170c4758`**, not a sequence of cumulative timings. Commit IDs identify the integrated implementations. Do not add savings or compare absolute times across GPUs. The last two rows each use the preceding integrated revision as A.

| Change (B) | GPU | A | ABBA, A → B | BAAB, A → B |
| --- | --- | --- | ---: | ---: |
| Retain local products and endpoint projections `2dfee7c4b5` | trillian A4000 | `14170c4758` | 325.780 → 308.584 | 326.778 → 310.040 |
| Tile joint product and pullback `83f3d534a0` | coraline A4000 | `14170c4758` | 326.009 → 299.316 | 330.219 → 303.997 |
| Local CG reverse CSR `0a3447a38d` | leeloo 4000 Ada | `14170c4758` | 255.84 → 209.53 | 256.58 → 210.18 |
| Same local change, R1 | leeloo 4000 Ada | `14170c4758` | 132.33 → 86.00 | 132.79 → 86.35 |
| Dense pullbacks `157ed54c70` | leto 4000 Ada | `14170c4758` | 259.86 → 200.70 (both orders pooled) | — |
| Fuse angular banks and group transpose rows by length `9eabf7465d` | trillian A4000 | `157ed54c70` | 182.222 → 133.598 | 186.079 → 136.304 |
| Cache compact send and joint responses `4d8c6b03da` | trillian A4000 | `9eabf7465d` | 132.976 → 117.424 | 135.203 → 119.225 |

**Memory tradeoff.** Mixed-enabled engines retain six local stages and three endpoint pairs directly in atom storage, adding 373,760 bytes per full R6 atom of capacity (29,960 narrow) for FP32 training. The separate `path_tape.cuh` cache stores one dual response per ordered path and output magnetic component, not raw moments or edges. Full R6 adds `3 × 24 × (2 × 1,050 + 1,500) × 8 = 2,073,600` bytes per cached atom: 399.46 MiB at 202 and 1,012.5 MiB at 512. The 1 GiB combined response limit excludes route metadata and allocator rounding. Reserve at most 517 full R6 atoms, or the engine capacity if smaller. Larger **actual calls** replay instead. MD-only engines allocate neither cache; FP64 and R1/R2 allocate no response tape.

**Checks.** With one engine, partially filled captured graphs at 202 → 517 → 518 → 202 atoms launched 6 → 6 → 0 → 6 cached-gradient kernels. Two replays into prefilled gradients agreed with forced recomputation within 1.62% of the [block error limit](CHECKS.md). Trained full and narrow R3–R6 controls covered both static and gated paths. Final R6 had 319/319 active blocks, maximum scaled mixed finite-difference error `3.695e-8`, and close-contact maximum stress error `8.874e-9` eV/Å³. Targeted memcheck, racecheck and synccheck reported no errors or hazards.
