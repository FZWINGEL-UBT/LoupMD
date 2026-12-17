# V43: does orientation cross two bonds?

**Yes on this probe.** On a fixed four-edge chain, the trained V43 EMA distinguishes twists that V35 and V42 cannot. Its peak torque is 6.74745e−5 eV/rad. Pairing the terminal atoms to cancel the transverse vector signal leaves 2.55058e−6 eV/rad. Cutting just the direct quadrupole transport then reduces the paired peak to 5.55e−17 eV/rad. This is a representation test on one synthetic geometry family, not a fit score, physical torsion prediction, or performance claim.

### What the controls distinguish

All coordinates below are in Å. In a periodic 32 Å cube put Ti B and D at x = −2.8 and +2.8, Sr C at the origin. Put the O terminals at (−x, r cos α, r sin α) and (+x, r cos β, r sin β).

* Five sites: x = 5.1, r = 1.8. The only undirected edges are AB, BC, CD, DE.
* Seven sites: x = 4.65, r = 2.75. Duplicate each O on the opposite side of the x axis at the same x. The extra edges are A′B and DE′, not A′A or E′E (5.5 Å).

Both directed 5.2 Å lists and displacements are checked at every evaluation. Every intended edge must also lie inside its species-specific S1 spline support. In the home representation no atom lies more than 6 Å from C; nonzero images are ≥20 Å away. A separate replay shifts the right terminal(s) by a lattice vector.

For fixed bond lengths, all local scalar invariants stay fixed. C's raw density is axial. On either side all tensors rotate with that side. Each V35 P14 term therefore sees either a common rotation or one rotated end facing an axial C. V42 passes functions of invariant site features and radial distances: it can transmit a change in AB length to C, but not the angle between these two end groups. The center-packet length intervention below checks this distinction on the actual fit.

In V43 the two neighbors can send nonaxial vector and STF components into C **before** its Gram/Gaunt contractions. For paired terminals, a half turn swaps identical O atoms at each end. This cancels transverse vectors and the x–transverse tensor components. With both central bonds axial, Q·u can carry only an axial vector, and STF(v⊗u) only an axial tensor. The only |m|=2 message into C is the direct C(r)Q term (C(r) denotes a radial coefficient, not the atom). Remove both of its polynomial coefficients in both ranks **before** the shared message normalization: zeroing only quadrupole output gains could leave angle information in the vector denominator. A second harmonic by itself would not isolate that path.

### Measurements

Scan α=0 and β=θ from 0° through 345° in 15° increments. Torque on a terminal group is Σ(yFz−zFy), positive about +x, in eV/rad. Compare the right torque with −∂E/∂θ by centered Richardson differences (0.006 and 0.003 rad). Differences use the learned residual: E0 and the radial ZBL core are constant under this twist. The raw point log also includes total energies. Check torque balance, E(−θ)=E(θ), odd torque, and π periodicity for the paired case. Compare energy and Cartesian forces after co-rotation by 0.37 rad, counterrotation (−θ/2,+θ/2), a dense Householder reflection normal to (1,2,3) and its negative, and the lattice shift. No trajectory was integrated.

The [native probe](../../tools/loup_f3r_screen/angular_twist.cu) passed all **16 scans** (246 oracle calls per scan). Both lists contained exactly 8/12 directed edges on the 5/7-site fixtures, including finite differences and the auxiliary length intervention. Nearest excluded distances were 5.36120/5.35934 Å. Minimum S1 support margins were 1.39299/1.01061 Å. Worst errors across all controls:

| Check | Maximum absolute error |
|---|---:|
| Total energy under orthogonal maps or image shift (eV) | 7.10543e-15 |
| Force component under the same transformations (eV/Å) | 1.73039e-15 |
| Analytic torque vs FD (eV/rad) | 6.98619e-14 |
| Sum of opposite torques (eV/rad) | 7.16590e-17 |
| Mirror relation, or paired half-turn (max of energy and torque errors in their own units) | 2.22045e-16 |

A separate Cartesian calculation reconstructed the two updated radial copies at **all five sites** at α=0.37, β=α+π/4 rad. Inputs were raw densities from the same EMA with only the four per-rank gains per species zeroed. The host calculation uses full 3×3 matrices, the Frobenius inner product, both normalized endpoint roles, the directed displacement, radial polynomials, gate, symmetric traceless projection and shared post-sum normalization. It checks each rank against the native post-transport densities, not the energy readout. Maximum (vector, STF) update norms: 6.13655e-2 / 6.22759e-2; maximum disagreement: 3.86371e-17 / 6.30629e-17 (ranks 0/1).

### Scan summaries

Energy span and discrete cosine coefficients c1, c2 are in eV (2/N sum of ΔE·cos(kθ)). Peak denotes max |τ|. ΔτA is the torque change on the **fixed** left group as the right group moves from −45° to +45°; ΔτE exchanges the two roles. All torques in eV/rad. Δpacket is the maximum absolute difference in C's normalized 14-packet for left x shifts +0.05 vs −0.05 Å at zero twist. m1 is the peak absolute transverse vector or xy/xz component at C, m2 the peak norm of ((Qyy−Qzz)/√2, √2 Qyz). V42 changes the center packet on a length perturbation despite its null torsion.

| EMA or intervention | N | Span | Peak | c1 | c2 | ΔτA | ΔτE | Δpacket | m1 | m2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 5 | 1.11022e-16 | 4.85723e-17 | -1.62138e-17 | 1.07345e-18 | 0 | 0 | 0 | 0 | 6.93889e-18 |
| B0 | 7 | 1.11022e-16 | 5.55112e-17 | 2.05830e-17 | -9.25186e-18 | 0 | 0 | 0 | 0 | 6.93889e-18 |
| V42 | 5 | 1.11022e-16 | 3.31766e-17 | -2.89049e-18 | -3.05222e-17 | 0 | 0 | 8.53384e-5 | 0 | 1.04083e-17 |
| V42 | 7 | 2.22045e-16 | 2.77556e-17 | -1.57939e-17 | -9.25186e-18 | 0 | 0 | 8.59820e-5 | 0 | 1.04083e-17 |
| V43 | 5 | 1.31907e-4 | 6.74745e-5 | 6.57190e-5 | -4.52514e-6 | -7.58306e-5 | -7.58306e-5 | 6.56190e-4 | 5.72854e-3 | 2.37433e-4 |
| V43 | 7 | 2.55058e-6 | 2.55058e-6 | 3.37028e-17 | 1.27529e-6 | -5.10116e-6 | -5.10116e-6 | 6.73639e-4 | 0 | 1.45746e-4 |
| gains_zero | 5 | 5.55112e-17 | 6.93889e-17 | 9.25416e-19 | -8.94198e-18 | 0 | 0 | 0 | 0 | 1.90820e-17 |
| gains_zero | 7 | 1.11022e-16 | 5.55112e-17 | -8.00360e-18 | -1.38333e-18 | 0 | 0 | 0 | 0 | 1.90820e-17 |
| rank0_only | 5 | 2.06626e-5 | 1.10186e-5 | -1.03332e-5 | 1.03292e-6 | 1.04737e-5 | 1.04737e-5 | 1.41699e-4 | 7.13184e-4 | 4.40531e-4 |
| rank0_only | 7 | 5.08753e-6 | 5.08753e-6 | 2.12693e-17 | 2.54377e-6 | -1.01751e-5 | -1.01751e-5 | 8.81778e-5 | 0 | 5.68372e-4 |
| rank1_only | 5 | 2.00559e-4 | 1.01459e-4 | 1.00047e-4 | -5.34693e-6 | -1.21082e-4 | -1.21082e-4 | 7.39271e-4 | 5.10398e-3 | 2.21913e-4 |
| rank1_only | 7 | 1.43903e-6 | 1.43903e-6 | 3.24174e-17 | 7.19517e-7 | -2.87807e-6 | -2.87807e-6 | 7.00876e-4 | 0 | 4.23231e-4 |
| no_Q_to_Q | 5 | 2.69336e-4 | 1.35433e-4 | 1.34427e-4 | -6.12965e-6 | -1.66609e-4 | -1.66609e-4 | 7.23839e-4 | 5.68912e-3 | 1.90820e-17 |
| no_Q_to_Q | 7 | 1.66533e-16 | 5.55112e-17 | -1.14833e-18 | -2.91389e-17 | 0 | 0 | 4.76536e-4 | 0 | 6.93889e-18 |
| v_to_v_only | 5 | 1.13770e-4 | 5.95977e-5 | 5.66060e-5 | -5.55602e-6 | -5.90058e-5 | -5.90058e-5 | 2.93109e-4 | 6.78486e-3 | 2.08167e-17 |
| v_to_v_only | 7 | 2.77556e-16 | 4.16334e-17 | 4.55863e-17 | -4.47929e-17 | 0 | 0 | 1.84393e-4 | 0 | 1.90820e-17 |

The last five controls use **one V43 checkpoint**, no refit or change to its statistics. Gain zeroing retains all projections and filters. A rank-only run zeroes the other rank's gains. The v→v-only run keeps only A among the four message polynomials; the role gate is unchanged. The two rank responses need not add at a nonlinear readout.

Predeclared gates in the executable: expected null span, torque and covariance errors <1e−10 in their respective units; active span, peak, relevant harmonic magnitude and opposite torque changes >1e−9. Active peak must exceed 100× the worst FD disagreement in the scan, and the FD error must be below 5e−11 + 1e−6 × peak. Independent message disagreement <1e−11 with updates >1e−9.

### Full V43 twists

ΔE relative to zero twist (eV), right torque and its FD estimate (eV/rad). Total zero-twist energies are −38.7884682241371 and −53.6549380634992 eV.

| Degrees | ΔE (5) | τ (5) | FD (5) | ΔE (7) | τ (7) | FD (7) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 | -1.69695e-6 | 1.29482e-5 | 1.29482e-5 | -1.70669e-7 | 1.27399e-6 | 1.27399e-6 |
| 30 | -6.76202e-6 | 2.56906e-5 | 2.56906e-5 | -6.37082e-7 | 2.20757e-6 | 2.20757e-6 |
| 45 | -1.51039e-5 | 3.79153e-5 | 3.79153e-5 | -1.27454e-6 | 2.55058e-6 | 2.55058e-6 |
| 60 | -2.65253e-5 | 4.91092e-5 | 4.91092e-5 | -1.91237e-6 | 2.21017e-6 | 2.21017e-6 |
| 75 | -4.06603e-5 | 5.84929e-5 | 5.84929e-5 | -2.37954e-6 | 1.27659e-6 | 1.27659e-6 |
| 90 | -5.69032e-5 | 6.50189e-5 | 6.50189e-5 | -2.55058e-6 | 3.12724e-22 | 0 |
| 105 | -7.43487e-5 | 6.74745e-5 | 6.74745e-5 | -2.37954e-6 | -1.27659e-6 | -1.27659e-6 |
| 120 | -9.17766e-5 | 6.47159e-5 | 6.47159e-5 | -1.91237e-6 | -2.21017e-6 | -2.21017e-6 |
| 135 | -1.07713e-4 | 5.60156e-5 | 5.60156e-5 | -1.27454e-6 | -2.55058e-6 | -2.55058e-6 |
| 150 | -1.20590e-4 | 4.14350e-5 | 4.14350e-5 | -6.37082e-7 | -2.20757e-6 | -2.20757e-6 |
| 165 | -1.28988e-4 | 2.20676e-5 | 2.20676e-5 | -1.70669e-7 | -1.27399e-6 | -1.27399e-6 |
| 180 | -1.31907e-4 | 1.05438e-20 | 0 | 0 | -6.23977e-22 | 0 |
| 195 | -1.28988e-4 | -2.20676e-5 | -2.20676e-5 | -1.70669e-7 | 1.27399e-6 | 1.27399e-6 |
| 210 | -1.20590e-4 | -4.14350e-5 | -4.14350e-5 | -6.37082e-7 | 2.20757e-6 | 2.20757e-6 |
| 225 | -1.07713e-4 | -5.60156e-5 | -5.60156e-5 | -1.27454e-6 | 2.55058e-6 | 2.55058e-6 |
| 240 | -9.17766e-5 | -6.47159e-5 | -6.47159e-5 | -1.91237e-6 | 2.21017e-6 | 2.21017e-6 |
| 255 | -7.43487e-5 | -6.74745e-5 | -6.74745e-5 | -2.37954e-6 | 1.27659e-6 | 1.27659e-6 |
| 270 | -5.69032e-5 | -6.50189e-5 | -6.50189e-5 | -2.55058e-6 | 9.38173e-22 | 0 |
| 285 | -4.06603e-5 | -5.84929e-5 | -5.84929e-5 | -2.37954e-6 | -1.27659e-6 | -1.27659e-6 |
| 300 | -2.65253e-5 | -4.91092e-5 | -4.91092e-5 | -1.91237e-6 | -2.21017e-6 | -2.21017e-6 |
| 315 | -1.51039e-5 | -3.79153e-5 | -3.79153e-5 | -1.27454e-6 | -2.55058e-6 | -2.55058e-6 |
| 330 | -6.76202e-6 | -2.56906e-5 | -2.56906e-5 | -6.37082e-7 | -2.20757e-6 | -2.20757e-6 |
| 345 | -1.69695e-6 | -1.29482e-5 | -1.29482e-5 | -1.70669e-7 | -1.27399e-6 | -1.27399e-6 |

### Reproduction

Native FP64, MatPES head, trained start32 seed-42 EMAs. Source fe1c4d6c62a9da08246b85798f6c6236d0ad9bad plus the linked probe. Trillian, exclusive RTX A4000 sm86, driver 595.99.02, CUDA 13.2.86. Raw log: `/mnt/homes/zwingel/loup-f3r-check/twist-fe1c4d6c62/evidence/full.log`. SHA-256:

| Input or artifact | Digest |
|---|---|
| V35 | 8ae1a5df5352b9fc679031b838bf86ad94550e4a935070201e358688f5e7fc09 |
| V42 | be3735c25611fdd8c63eb3e5ea9935d4c35a16f08fd93b4926d3f91ae46e40a0 |
| V43 | 5d3b132502cc2c4827e801462d7132e8b44070cb9b6f2efb70ac5073f1b3d072 |
| Probe | 8ee63f3820a0a72d3648b149f96352d5cd84559daf09ce2e01e55fc7ed78943d |
| Binary | edb8782027597afacc70b0cdb201860dff6d8efdf392ef261926bc6696db2188 |
| Log | 68929bc4d6dafaae9195d00b211b983e84ce85255e0a234aff19700fbdfb9f61 |

From the repository root on the workstation, with a fresh scratch directory under the shared home:

~~~bash
set -euo pipefail
root=/mnt/homes/zwingel
scratch=$(mktemp -d "$root/twist.XXXXXXXX")
source "$root/loup-f-experts/exp1/guard_idle.sh"
loupf_scale_setup "$scratch"
export NVCC_CCBIN=/usr/bin/g++ LOUP_CACHE_DIR="$scratch/plan"
nvcc -O3 -std=c++17 -arch=sm_86 --expt-relaxed-constexpr -Iinclude -Isrc \
  tools/loup_f3r_screen/angular_twist.cu -ldl -o "$scratch/twist"
ck=$root/loup-f3r-kernel
guard_idle_once || exit 75
python3 "$root/loupmd-s140-20261119/gpu_guard.py" "$scratch/twist" \
  "$ck/hybrid43/b0/final.loupf" "$ck/hybrid42/bj/final.loupf" "$ck/hybrid43/bj/final.loupf"
~~~
