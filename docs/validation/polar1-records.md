# MACE-POLAR-1: k-space paths and Born effective charges

Repository record, not part of the documentation site. The user-facing summary is in the
[models guide](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/guide/models.md)
and in the [large cells guide](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/guide/large-cells.md).
Measurements are from the 0.0.7 release notes in `CHANGELOG.md`, on an NVIDIA RTX 5060 Ti and an A100.

## Direct sum or smooth-PME mesh

MACE-POLAR-1's long-range terms (monopoles and dipoles, both spin channels; energy, forces and stress) can be
summed directly over the k-vectors inside the model's cutoff (1.85 / A), or run on a smooth-PME mesh with B-spline
order 8, grid spacing at most 0.7 A and FP64 cuFFT transforms. The direct sum costs O(N^2) at fixed density, so the
mesh wins on large cells. Both paths pass the accuracy gate for `polar1-s`, `polar1-m` and `polar1-l`.

Measured MD-step time of the mesh path relative to the direct sum (POLAR-1-M, 0.0.7):

| System | RTX 5060 Ti | A100 |
| --- | --- | --- |
| POLAR-1-M, NaCl 216 atoms | 1.60x | 1.31x |
| POLAR-1-M, NaCl 13,824 atoms | 0.93x | 0.80x |
| POLAR-1-S, 4,096 atoms | - | 1.96x |
| POLAR-1-S, 32,768 atoms | - | 0.75x |

By default (`LOUP_POLAR_KSPACE=auto`) the engine times both paths at the system's size in its first pass, and again
when the atom count or the cell's k-vector count changes, and keeps the faster. `LOUP_POLAR_KSPACE=direct` or `mesh`
forces one; `LOUP_DEBUG_POLAR_KSPACE=1` prints the timings; `LOUP_POLAR_MESH_SPACING` and `LOUP_POLAR_PME_ORDER`
change the grid. Without cuFFT the direct sum runs alone.

## Born effective charges

`LoupEngine.born_charges(positions, cell)` returns the Born effective charges
Z*_(i,ab) = d mu_a / d r_(i,b) of a MACE-POLAR-1 model, where mu is the cell's dipole from the model's final charges
and atomic dipoles, as MACE's own `dipole` output forms it. Every dependence of the charges on the positions is
differentiated (message passing, charge equilibration and the self-consistent steps) by seeded backward passes:
seven force calls in all. It is not part of the MD loop. With `receivers=` it runs in tiled calls.

Z* of a single atom depends on which periodic images the positions name. Summed over a sublattice of a crystal and
divided by the number of cells it is the zone-centre Born charge that DFPT reports; the sum over all atoms is the
total charge. `frame="atom"` measures each atom's charges from the atom itself (minimum image; three force calls per
atom; `atoms=` picks some). POLAR-1's charge equilibration answers one atom's move across the whole cell, so that
frame does not converge with the cell size.

The method follows ERStream (Yu, Chen and Zhong, arXiv:2611.37665v1, Methods Eq. 7). ERStream's charges are local
and scaled by a factor fitted to DFPT; POLAR-1's are not local, so LoupMD differentiates all of them and fits
nothing. The k-space mesh idea comes from ERStream's Methods Eq. 5-6; what LoupMD took from it and what differs is
in [ERSTREAM_IDEAS.md](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/ERSTREAM_IDEAS.md), which also compares
the models' charges with DFPT.
