# What can two disconnected fragments tell F3R?

**Neither R1 nor R6 can distinguish the separation or relative orientation of disconnected rigid fragments.** At 7 Å the trained models gave zero force along the separation for both orientations. The exact fixed-charge example below gave +0.096854 and −0.096854 eV/Å. A finite-range network can propagate along a path, but extra message-passing stages cannot cross an empty gap. This is a representability test, not a DFT error or an electronic response measurement.

## Matched neutral counterexample

[response.cu](../../tools/loup_f3r_physics/response.cu) uses two identical rigid Sr/O motifs in vacuum, no periodic images. The first Sr and O sit at $(0,-b/2,0)$ and $(0,b/2,0)$; the second pair at $(d,-sb/2,0)$ and $(d,sb/2,0)$, with $b=2.5$ Å and $s=+1$ (parallel) or $-1$ (antiparallel). The closest cross distance is $d$ in **both** orientations. Species, atom counts, intrafragment distances and model head are unchanged.

For the analytic comparison only, assign fictitious charges $+e,-e$ to each pair. These are **not** Sr/O oxidation states, measured charges, model inputs or training labels. Each motif has zero net charge and a permanent dipole. Subtract the isolated pair energies; the two side and two diagonal Coulomb terms then give, with $r=\sqrt{d^2+b^2}$ and $k=14.39964547842567$ eV Å,

$$
E_{\rm int}=2sk(1/d-1/r),\qquad F_{B,x}=-\partial_d E_{\rm int}=2sk(1/d^2-d/r^3).
$$

The parallel and antiparallel signals are exact opposites. The large-distance limits are $sk b^2/d^3$ and $3sk b^2/d^4$. This is unscreened, permanent-charge electrostatics, **not** induction, charge transfer, or a proposed correction to the checkpoint.

For the native FP64 evaluator we compute $E(AB)-2E(A)$, including the complete core and atomic offsets, and sum the two native x forces on B. At $d\ge r_c$ the graph is a disjoint union. Each local update and transport operation depends only on its component; the invariant atomic readout adds. Thus $E(AB)=E(A)+E(B)$ and the interaction force vanishes, independently of training. Even a common fitted constant for the two orientations must miss at least one of the opposite analytic energies by at least their magnitude.

## Measured controls

[Start32](SCREEN.md#do-full-width-models-learn-in-the-first-32-updates) final EMAs, MatPES head, $r_c=6$ Å. Entries are **interaction energy (eV) / rigid-translation force (eV/Å)**. Zero denotes magnitude below $2\times10^{-14}$ in the respective units.

| d (Å) | Orientation | R1 | R6 | Fixed charges |
|---:|:---|---:|---:|---:|
| 3.750 | parallel | 0.110563 / 0.384173 | −0.007762 / −0.048098 | 1.289822 / 0.868259 |
| 3.750 | antiparallel | 0.116160 / 0.344513 | −0.000488 / −0.195505 | −1.289822 / −0.868259 |
| 5.960 | parallel | 1.2465e−6 / 9.6711e−5 | 4.5080e−7 / 3.9320e−5 | 0.376136 / 0.174975 |
| 5.996 | parallel | 1.1268e−9 / 8.4849e−7 | 2.5003e−10 / 1.9314e−7 | 0.369906 / 0.171189 |
| 6.000 | parallel | 0 / 0 | 0 / 0 | 0.369222 / 0.170774 |
| 6.004 | parallel | 0 / 0 | 0 / 0 | 0.368539 / 0.170361 |
| 7.000 | parallel | 0 / 0 | 0 / 0 | 0.239685 / 0.096854 |
| 7.000 | antiparallel | 0 / 0 | 0 / 0 | −0.239685 / −0.096854 |
| 12.000 | parallel | 0 / 0 | 0 / 0 | 0.050446 / 0.012348 |

Both orientations were checked at every separation. At 3.75 Å every cross contact is present and both native energies and forces respond. This checks connectivity, **not** short-range accuracy against artificial charges. Reducing the distance to the cutoff from 0.04 to 0.004 Å shrank the native energy and force in every case, consistent with the smooth cutoff. At and beyond it the largest energy residual was $1.066\times10^{-14}$ eV. Every atomic force component agreed with the correspondingly oriented isolated motif within $4.441\times10^{-16}$ eV/Å, not just the net translation force.

Fourth-order centered energy differences with step 0.001 Å at 3.75, 5.96 and 7 Å gave maximum absolute force discrepancies of $2.841\times10^{-11}$ (R1), $5.699\times10^{-11}$ (R6) and $6.263\times10^{-13}$ (Coulomb) eV/Å. A common rotation and translation preserved energy and transformed the native force vectors; total force balanced. No corresponding residual exceeded $4.302\times10^{-16}$ in eV or eV/Å.

## What an actual electronic response claim would require

- **Define the observable and method.** Fix the electronic-structure method, ionic cores, basis/grid, spin and electron count, electrostatic boundary conditions and potential reference per head. Obtain method-matched densities with normalization and provenance, and paired perturbations (e.g. fields or fragment separation) for density differences, dipoles or polarizabilities. Specify any density partition; site charges are not unique observables. Energy, force and stress alone do not identify a charge density.
- **Expose supervision.** Freeze disjoint systems, methods and perturbations before fitting. Declare which density or response targets enter training, their units, loss weights, missing-label masks and evaluation-only roles. Do not silently use synthetic charges, inferred oxidation states or held-out densities as labels. Compare against a matched energy/force/stress-only fit.
- **Specify a separate nonlocal energy.** For example, a constrained variational hypothesis would define $E=E_{\rm short}+\min_{Cq=Q}U(q;R,h)$, with explicit long-range boundary conditions, self terms, short-range damping and a decomposition that avoids double counting. Require a stable constrained minimum (positive curvature on allowed variations for a quadratic solve), correct dissociation and fragment charge constraints, and converged residuals. Differentiate the same energy for forces and strain, accounting for geometry-dependent constraints and nonstationary solve errors. A local auxiliary charge head by itself cannot bridge these fragments.
- **Validate separately.** Test charge conservation, response sign, screening and asymptotic decay against independent method-matched calculations, then forces, stress, symmetry, close contacts, solve tolerance and energy conservation. Fixed charges here test none of the density or polarization claims. [Hu et al., FACTO-ACKS2](https://arxiv.org/abs/2612.23832) is a contrasting approach, not implemented or evaluated here.

## Reproduce

Build against the same engine and compiler as the MD driver, from the LoupMD root. Run only inside the workstation GPU guard. The command prints both orientations at all distances as CSV and check maxima on stderr; failures exit nonzero.

```bash
arch=sm_89
bin=build/loup_f3r_md/$arch
make -C tools/loup_f3r_md NVCC="$CUDA/bin/nvcc" ARCH="$arch" engine
"$CUDA/bin/nvcc" -ccbin "$CUDA/bin/g++" -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc \
  -O3 -std=c++17 -arch="$arch" --expt-relaxed-constexpr -Iinclude -Isrc -Itools \
  tools/loup_f3r_physics/response.cu "$bin/engine.o" -ldl -o "$bin/response"
ck=/mnt/homes/zwingel/loup-f3r-screen/start32
python3 "$GPU_GUARD" "$bin/response" matpes "$ck/R1/final.f3r" "$ck/R6/final.f3r"
```

Guarded leeloo, unshared RTX 4000 Ada at launch, CUDA 13.2.86, GCC 13.4, driver 595.99.02, MD engine `ce0b95054c6e`. Raw run: `/mnt/homes/zwingel/loup-f3r-response/ce0b95054c6e/audit.log`. SHA-256:

| Artifact | Digest |
|---|---|
| R1 | `403b55bf68361efa390e2821220b95058231d9dd09fb55547484726881ff08d9` |
| R6 | `555cf1ba664d761b0d890d30c09936f160542a4143b392b5e10a376eec222a99` |
| `engine.o` | `5fdbe09384ed48a2e67dd5007582fe930bb3738f6c32ca2cf24c0a27fe91f2d6` |
| `response` | `865aef7ff0ab773d5f01136f9c5881d73565bf4b0bcb5aca84c4147bf9740833` |
