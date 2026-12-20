# FACTO-S reconstruction: what the V48 comparison tests

V48 tests a **locally implemented, freshly trained five-block FACTO-S backbone** on the matched Loup data and optimizer. It is not Liu et al.'s trained FACTO-OAM-S or FACTO-MPA-S, their v1.5 inference engine, or the charge-aware FACTO-ACKS2 model. A difference from MIRAP or V44 includes the elemental encoding, core and readout, not just tensor mixing. See [mixed T24](DATA.md#facto-s-reconstruction-on-mixed-t24-preregistration) and [nested controls](CEILING_SCORE.md#facto-s-reconstruction-fixed-nested-comparisons).

## Sources and access

| Source | What can be established |
|---|---|
| Liu et al., [FACTO, arXiv:2611.03276v2](https://arxiv.org/pdf/2611.03276v2), §§2.1, 4.1, Appendix Note 1, Table A1 | Architecture below. The [article record](https://arxiv.org/abs/2611.03276v2) specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the article. That is not evidence of licensing for software, trained parameters or a feature table. |
| Same paper, §§2.2, 4.2, Tables A2–A3 and refs. 52–53 | MPA: MPtrj + subsampled Alexandria from scratch. OAM: OMat24 pretraining followed by MPtrj + subsampled Alexandria. The cited isolated energies are **not** the descriptors. The paper's Muon/AdamW recipe and elemental references are not the matched Loup fit. v1.5 changes inference, not the architecture or weights. |
| Hu et al., [FACTO-ACKS2, §6.2](https://arxiv.org/abs/2612.23832) | Different backbone settings and charge model; neither is used here. |
| [IUPAC periodic table](https://iupac.org/what-we-do/periodic-table-of-elements/), Cordero et al. [Covalent radii revisited](https://doi.org/10.1039/B801115J), [ASE 3.26.0 data](https://gitlab.com/ase/ase/-/blob/3.26.0/ase/data/__init__.py#L440-534) | Independent reference for our constructed input, not a published FACTO encoding. The radii are already present in the Loup dataset header. |
| Ziegler, Biersack & Littmark (1985), Liu ref. 15; Ko et al. [MatGL](https://doi.org/10.1038/s41524-025-01742-y), Liu ref. 16; [NuclearRepulsion](https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/layers/_zbl.py#L34-L93) and [polynomial cutoff](https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/utils/cutoff.py#L7-L27) | Mathematical convention selected for the unspecified screened term. MatGL is a [separate BSD-3-Clause project](https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/LICENSE), not a FACTO release. |

As of 20 December 2026 the paper and searches of [GitHub](https://github.com/search?q=%22FACTO-OAM%22+in%3Areadme&type=repositories), Hugging Face ([OAM](https://huggingface.co/api/models?search=FACTO-OAM), [MPA](https://huggingface.co/api/models?search=FACTO-MPA)) and [DataCite](https://api.datacite.org/dois?query=titles.title:%22fast%20atom-centered%20tensor%20operator%22) did not identify a verifiable author release of the implementation, weights, feature table or numerical reference cells. This is an access finding, not proof none exists. The checks below use public equations and constants, not downloaded executable code, packages or checkpoints. **There is no author-engine parity result.**

## Paper specification and local choices

* **Geometry (Eqs. 1–3).** Directed periodic edges include nonzero self-images; omit the zero self edge. Table A1 gives 6 Å, 65,536 maximum neighbors, 32 Gaussians centered at `n/31` for `n=0..31` with width `2.5/31` in `r/6`. The learned envelope is `χ=f₆(1−f₁)` where `f_R=1−84t⁶+216t⁷−189t⁸+56t⁹` for `t=r/R<1`, zero thereafter. Use `φ=χ·Gaussian`, `ρ=χ·SiLU(Wρ φ+bρ)` and bias-free `ξℓ=Wξℓ φ`. Radial filters and integral-normalized real harmonics are shared across blocks. This C³ envelope is **not** the pair cutoff.
* **State and messages (Eqs. 4–11).** Start with a learned 31→384 affine map followed by SiLU and zero tensors. Five blocks, residual increment `1/√40`, three scalar groups of 128, degrees 1–4 with 128/64/32/16 channels (1,072 tensor components). Scalar normalization uses mean square `ν` over 384 channels. Each tensor channel divides by `√(ν+mean_m(T²)+ε)`, not a standalone tensor RMS. Both streams have learned gains. Queries are grouped; keys and values are shared. Scalar attention drives injection from the **sender** through `ξℓ Yℓm`; feedback contracts channel projections over `m`. S has **no Tensor Transport**, not zero tensor features. Only scalars update in block five.
* **Choices not uniquely specified.** Set `ε=10⁻⁸`. Packed Q/K/V widths 384/128/128, attention output 384, U and V each preserve their angular channel widths, concatenated feedback 240→384. Include biases on scalar affine maps, including projected injection coefficients, except the explicitly bias-free maps; no additive bias on equivariant components. Block one drops the feedback and its gated scalar projection: with `T=0` their only possible effect is a constant gate multiplying an affine map, absorbable in the other scalar affine map. This does not imply identical optimization under a redundant parameterization.
* **Energy (Eqs. 12–13).** Concatenate all five **post-block** scalar states. For a selected head the learned contribution is `δ_Z + λ_Z wᵀ(h_cat−h_iso(Z))`; the 1,920-vector `w` is shared over species and bias-free. Add the fixed reference and the screened pair energy once each. The isolated path has no neighbors, not necessarily zero hidden state: scalar biases survive. With matched parameters the isolated energy must be `E₀(Z)+δ_Z`; the network and scale derivatives cancel, while the selected shift derivative is one. The local mixed comparison uses separate readouts for the two DFT heads and their matched references, not the paper's elemental energies.

The implied backbone parameter count is **4,251,136**: 12,288 input + 20,352 radial + 2,880 gains + 1,232,000 QKV + 739,200 attention output + 1,700,160 scalar updates/injection + 370,176 feedback + 174,080 U/V. Add `heads × (1920 + 2 × species)` for readouts (4,255,308 total with 2 heads and 83 elements). This is a shape calculation for the reconstruction, not a reported paper count.

### Independent symmetry criterion

For unit directions `u,v`, the [spherical-harmonic addition theorem](https://dlmf.nist.gov/14.30.E9) gives `Σ_m Yℓm(u)Yℓm(v)=(2ℓ+1)Pℓ(u·v)/(4π)`. With no transport, each stored tensor channel is a sum of such harmonics times invariant coefficients. Therefore normalization powers and every U/V contraction reduce to sums of these pairwise kernels. Induction over the blocks gives invariance under **all** orthogonal maps `Q`, including reflection of a chiral environment with the entire cell. The derivative of the angular dot product with respect to the first displacement is `(v−(u·v)u)/r`, also valid at collinearity. Thus energy and parameter gradients must be unchanged, forces transform as `QF`, virial as `QWQᵀ`. A different orthogonal harmonic basis within each degree is harmless. This is a mathematical criterion, not a measured CUDA result.

## Fixed input: R31, not the authors' feature table

Appendix Note 1 after Table A3 gives the size and broad nature of the features but not their identities, units, scales or missing-value policy. [Our encoding](../../tools/loup_f_gate1/facto_elements.hpp) uses one-hot group (18), period (7) and block (s,p,d,f), then `Z/89` and covalent radius in pm divided by 260. He uses group 18 and s. La–Lu and Ac use the group-3 **slot** and f, not a claim about disputed group boundaries. Rows are indexed by atomic number, not contiguous model type. Outside H–Ac is rejected; no imputation.

The [mixed vocabulary](medium_e24.json) omits Z=10 and 84–88 from H–Ac. The [nested vocabulary](../../tools/loup_f3r_data/ceiling_release.json) additionally omits 2,18,36,54,64,70. Both reach Ac (89). All rows are distinct because of scaled Z. The **linear ranks** are 28 on all 89 or mixed 83, and 26 on nested 77, not 31:

1. Group and period columns have equal sums. K through Kr (through Br without noble gases) span one period across every represented group; H, Li, Na, Rb, Cs and Ac attach the other six periods to represented groups. This gives ranks 24 and 23.
2. Block totals equal group totals and `d+f` is exactly the sum of groups 3–12. The contrast La−Cs−Sc+K isolates the f-vs-d distinction beyond additive group and period effects. He−H−Kr+K adds an independent s-vs-p distinction only when noble gases are present; without He, s is exactly groups 1+2.
3. La, Ce and Pr share all indicators. Their consecutive atomic numbers and radii 207, 204, 203 pm give two independent remaining directions. Adding a constant bias column does not increase these ranks.

## Independent CPU checks and replay

[Standalone checker](../../tools/loup_f3r_screen/facto_contract.cpp), C++17 only. It walks the table by blocks and tests the actual header's 89 rows, invalid inputs and scaled values. Radius fingerprint `c22d2a7a09615940`: start at `14695981039346656037`, XOR each **integer** radius in pm from the linked ASE H–Ac series in Z order, multiply by `1099511628211` modulo 2⁶⁴ after each radius. No species zero.

For the [native core](../../tools/loup_f_gate1/facto_core.h), Eq. 13 specifies screened repulsion inspired by MatGL; Table A1 specifies 6 Å. **Our choice** is the fixed MatGL default in real arithmetic, not its trainable option or framework rounding. For `0<r<6`, define `a=0.8854×0.5291772105638411/(Zᵢ^0.23+Zⱼ^0.23)` Å, `y=r/a`, `t=r/6`, `g=1−10t³+15t⁴−6t⁵`. Let `Mₙ=Σₖ cₖ bₖⁿ exp(−bₖy)` with `c=(0.18175,0.50986,0.28022,0.02817)` (sum 1) and `b=(3.19980,0.94229,0.40290,0.20162)`. Full pair energy is `14.399645351950548 Zᵢ Zⱼ g M₀/r` eV, zero from 6 Å. Count half per directed edge. No short-range suppression on this core.

The CPU check independently removes the Coulomb factor and C² cutoff, and compares screening to `M₀` and logarithmic slope `−r E′/E` to `1+y M₁/M₀+30t³(1−t)²/g` using long-double moments and a Bernstein cutoff. It requires positive energy and negative derivative inside, exact zeros outside. All 89² ordered pairs at 0.0625, 0.75, 1, 2, 3, 5.75, the representable predecessor of 6, 6 and 6.125 Å. No labels or trained model involved.

Measured on `murphy`, CPU only, g++ 11.4.0, `-std=c++17 -O2`:

| Precision | Samples | Worst relative screening error | Worst relative slope error | Limit for each |
|---|---:|---:|---:|---:|
| FP64 | 71,289 | 4.295392e-15 | 6.398419e-16 | 1e-13 |
| FP32 | 71,289 | 2.546339e-6 | 4.037174e-7 | 1e-5 |

Replay in a private workstation checkout with a private writable scratch directory under `/mnt/homes/zwingel`:

```sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$PWD"
g++ -std=c++17 -O2 tools/loup_f3r_screen/facto_contract.cpp -o "$TMPDIR/facto_contract"
"$TMPDIR/facto_contract"
```

The measured replay used native headers from V48 revision `7e80c7090b4e51cfbcd0f86d1a8fc02f5ada2bb1` (release `source.tar` SHA-256 `b289bb661e84aa652bcbd3dcb1cbad2d2667151b974fb494a4cd61798d074490`) and the standalone checker linked above. Individual SHA-256 values:

```text
85c5151979ba4be98ac8fcf6e3fa7f922e39165a22015907dbd8de673ee4fad2  tools/loup_f3r_screen/facto_contract.cpp
d502941285a2f3569c4869698696b4615fd66e53fb5415682be8cdcb9fcee13b  tools/loup_f_gate1/facto_core.h
d2dc1d827426cf05c988d6cfcca09d786b06282359af21cdbe89dcef0b1b63d2  tools/loup_f_gate1/facto_elements.hpp
46c1d728187e75843265f5f90b0ba889de76643dcdfca9c9080a618a4cd8e4bc  tools/loup_f_gate1/common/extxyz_dataset.hpp
```

These host results do not test CUDA arithmetic, graph multiplicity, core subtraction in the loss, learned gradients, dynamics or the authors' predictions. See the [independent trained-model checks](FACTO_CHECKS.md) for the numerical gates, including improper transformations, isolated gradients and the initial precision failure.
