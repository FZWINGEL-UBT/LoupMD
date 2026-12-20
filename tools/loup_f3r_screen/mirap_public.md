# MIRAP-S and MIRAP-M public inference controls

This checks the native local potential, not training accuracy. It uses no dataset,
DFT labels or fitted T parameters. The 89-element [MIRAP OMat24 release](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.0)
(CC BY 4.0, [Wu et al.](https://arxiv.org/abs/2612.16718), [OMat24](https://doi.org/10.1038/s43588-026-00996-w))
is **not** initialization for the matched two-head fits. Only the pinned text
export is read. Keep it, the derived weights and all predictions in a private
scratch directory outside the checkout; do not redistribute them.

## CPU reference

Use a clean CPython 3.12 environment on Linux x86-64 on a CPU workstation.
Set `P` to a new private directory under `/mnt/homes/zwingel` and `SRC` to
`tools/loup_f3r_screen` in the source snapshot. Run from the private directory
with caches and temporary files there. No CUDA extras, PyTorch or `.pt` files.

```sh
umask 077
cd "$P"
export HOME="$P" TMPDIR="$P" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
python -m pip install --only-binary=:all: numpy==2.5.5 mdapy==2.3.0
curl -fLSso mirap-s-omat.txt.xz https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-s-omat.txt.xz
python -I "$SRC/mirap_public.py" "$P"
```

For **M**, use a different private directory and replace the last two commands with:

```sh
curl -fLSso mirap-m-omat.txt.xz https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
python -I "$SRC/mirap_public.py" "$P" M
```

[Published archive SHA-256](https://github.com/mushroomfire/MIRAP_models/blob/v1.0/SHA256SUMS):

* S (default): `f1d50254711f09ad85151511e3ca12ff876eb2ac1083f048818dc2cfae15d09e`
* M: `6aea5271596cdab093ead5ac9ce736cb0190331c82c33406ae1de156b44ae72a`

The script checks this before decompression. The [CPU MDAPY 2.3.0 wheel](https://pypi.org/project/mdapy/2.3.0/#files)
(cp312-abi3 manylinux x86-64) has SHA-256
`e1d48453ce690d72365f5a1e01a0e64c504adeadd01dd2ccd2b38e9942ce2763`.
`public.json` records versions, source and artifact hashes and per-case
readout discrepancies. [MDAPY](https://github.com/mushroomfire/mirap/blob/9b81c2d8af5326608e497a0806b9d60fa9388264/docs/md/mdapy.md)
evaluates the original archive in double precision independently of the importer.
`probes.xyz` carries its energies, forces and tensile stress `−virial / volume`;
`descriptors.tsv` carries its standardized 119 (S) or 393 (M) fitting features
per atom. In M mode `alpha.tsv` holds eight per-frame composition weights
independently reconstructed from the text in NumPy, **not** MDAPY outputs.

The [text format](https://github.com/mushroomfire/mirap/blob/9b81c2d8af5326608e497a0806b9d60fa9388264/docs/reference/model-file.md)
[folds](https://github.com/mushroomfire/mirap/blob/9b81c2d8af5326608e497a0806b9d60fa9388264/docs/reference/export.md)
FiLM into `[centre, sender, basis, channel]` coefficients. Verify centre
independence and pack scalar then angular channels by sender. The 11 fixture
species fit within 32 identity embedding columns: put each expert's per-type
bias into the corresponding first-layer input row and zero its shared bias.
This preserves the function, not the original trainable factorization.
`folded.bin` is little-endian FP64: E0, means and inverse spans, sender table,
mixes/probes and one-head fitting parameters. The M matrices have shape
`[8, 2, rows, 128]` (rows 425 then 256); the second index selects the
left or right output slab, not an additional expert. Before exporting, check the
reconstructed readout plus text ZBL against MDAPY total energies using MDAPY
features (absolute `1e-9` eV plus relative `1e-11`). This CPU check alone does
**not** verify the native descriptor or forces.

## Native comparison

Compile in the same source snapshot as the other numerical checks, for the
actual verification device. In a separate shell, inside the authorized workstation
GPU guard, run the second command with the private fixture directory:

```sh
nvcc -O3 -std=c++17 -arch=sm_89 --default-stream per-thread --expt-relaxed-constexpr \
    -I"$SRC/../../include" -I"$SRC/../../src" -DLOUPF_F64 "$SRC/mirap_public.cu" -ldl -o "$P/mirap_public"
"$P/mirap_public" "$P"
```

For M, use `"$P/mirap_public" "$P" M` instead. Use the same executable
without `M` for a separate S replay, pointing at the S directory.

One packed FP64 evaluation covers 41 atoms in 12 periodic cells: monatomic
self-images, a skew oxide, its permutation and doubled cell, a different alloy
on the same coordinates, a sub-ångström Si–O contact, and Na–Cl at 5 and 6 Å
and ±0.001 Å about each cutoff. The native code uses its own neighbours,
Schmidt moments, Gaunt contractions, composition gate and ZBL. Add back E0 and
ZBL exactly once. Compare every standardized feature, energy per atom, force
component and independent `dE/dstrain = volume × stress` component. Acceptance
is `absolute + relative × |reference|`, not a pooled RMSE:

| Quantity | Absolute | Relative |
|---|---:|---:|
| Standardized descriptor | 1e-8 | 3e-8 |
| Energy (eV/atom) | 1e-7 | 1e-8 |
| Force (eV/Å) | 1e-6 | 1e-7 |
| Strain derivative (eV) | 2e-6 | 1e-7 |

The raw export stores `1.4142135381698608` on the 43 (S) or 111 (M) off-diagonal Gram
entries, whereas native FP64 evaluates √2. No normalization is adjusted to
hide this difference. This check bypasses the FiLM compiler; it is separate
from the scratch-parameter, differentiation and fixed-composition MD checks.

## V47 public M parity and S replay

Check all 393 native features, including the 70 depending on degree four:
134, 224, 244, 334, 444, diagonal 4 and same-channel 134. Each of these 70
must span more than `1e-8` across the cells. Compare every native expert
weight to `alpha.tsv` with absolute and relative tolerances `1e-12`.
The [M preset](https://github.com/mushroomfire/mirap/blob/5ac35b35573150e3797ac40b555e3675b317ddfc/mirap/presets.py)
has widths 24/12/10/8/6 and probe ranks 4/4/2/2. Agreement includes the
learned energy and linear terms as well as derivatives through the invariants.

The M CPU readout reconstruction differed by at most `2.14e-14` eV per
cell. Minimum degree-four feature span in MDAPY: `0.0141148`. All eight
reference gate weights varied by more than `0.08` across compositions.

**M and S each passed 12/12** in one shared packed FP64 checker build
(RTX 4000 Ada, driver 595.99.02, nvcc 13.2.86). All 70 degree-four M
features were active; the minimum native span was `0.01411480547`. The
largest absolute expert-weight difference was `3.33e-16`. The compressed
case had the largest absolute differences in each column for both tiers:

| Tier | Standardized feature | eV/atom | eV/cell | eV/Å | Strain derivative (eV) |
|---|---:|---:|---:|---:|---:|
| M | 1.370036118e-8 | 4.943568577e-8 | 1.483071e-7 | 4.091526762e-7 | 3.084271327e-7 |
| S replay | 3.241874613e-8 | 8.065890178e-8 | 2.419767e-7 | 3.499713159e-7 | 2.469005551e-7 |

The S fixtures were byte-identical; the native S results agree within
the original tolerances, not necessarily bit for bit. The V47 build
used the candidate files overlaid on the base archive. Its 31 Gate 0/1
headers match the released source archive for native V47
`3d548451a94f33ac45ee67874d8cc16ebf0770e9`. Header-set hashing follows
the same convention as V46 below.

| M private artifact | SHA-256 |
|---|---|
| `mirap_public.py` | `8954a4d3ee994ea44f874a72ab7a6f3dc6db792db7e20a61525b2841e9d92480` |
| `probes.xyz` | `1c61a604754e60803bab05280591490936ab2793ae3621fa44660306af0b12be` |
| `descriptors.tsv` | `637b8880f5dfe60cefe01a1c64adf17aed129e28344da6ad6ec321fc72fa82a8` |
| `alpha.tsv` | `ac67f027a6556aed42666ab5660b96b3d76fa23d6601cd6a56fc915ec9753b0b` |
| `folded.bin` | `5f1d596df063abea86897d4991390538099e0213c84487d5fbfef9bb76524abb` |
| Base source archive | `f4670a80deb0c23f3e95caae2272adfe5d18cc254bf44da60642f24042411a85` |
| Candidate overlay | `6bf09109a8cf79b16c6a58a24b83eee5dd2f37ff2b97fe557526a7d083aa5d31` |
| V47 release source archive | `0ba9cf0329e8554ad4ac450f7da00b6a4adef317e12425be5d887727059c01a0` |
| 31 overlaid Gate 0/1 headers | `2841a64575cd7b667da325f78c8cd05a0c90271954f5e34eb935b5eb900d50e2` |
| `mirap_public.cu` | `52a14ca1ad739835f989dab8d2aa535111804cce2749d5e98d6bb121cb3b83a3` |
| `mirap_public` | `3d141b13966f9aacd1146c2e8e1e1f73faa9d1a9c7f292de6479ccf1cc092a99` |
| `public_M.out` | `d69bd5c55fae4a2cbe602106fc102998d63bff575ae26659382fff819e89070f` |
| `replay_S.out` | `4051fed3db866d6901a320ffef96f66b1791d46166b5255c3c42486a22c3977a` |

## Original S reference result

For an exact historical source replay, use the V46 revision below for both
the checker and engine. In a separate private directory the shared importer
reproduced the S `probes.xyz`, `descriptors.tsv` and `folded.bin` byte for byte.

**12/12 passed** with the packed FP64 path on an RTX 4000 Ada (driver
595.99.02, nvcc 13.2.86). The compressed case had the largest differences
in every column. These maxima are absolute component errors, not averages.
The CPU reconstruction from MDAPY features differed by at most
`1.56e-14` eV per cell.

| Cases | Standardized feature | eV/atom | eV/Å | Strain derivative (eV) |
|---|---:|---:|---:|---:|
| All 12 | 3.242e-8 | 8.066e-8 | 3.500e-7 | 2.469e-7 |
| Six cutoff probes | 6.246e-17 | 2.887e-15 | 5.552e-16 | 3.331e-15 |

Replay with native V46 `da894189d2d45de6cbf7261fff67054e0c37bb0c`.
The candidate and release archives have byte-identical sets of 31 headers
(`.h`, `.hpp`, `.cuh`, `.inc` under `tools/loup_f_gate0/` and `tools/loup_f_gate1/`).
SHA-256 of their `sha256sum` lines in path order, with paths relative to
the repository root, is `677b5e5e0df2b9e71453a793a1b6615f636beac9df5611884a4f9cdb7b8db249`.
This binds the packed checker inputs only; no MD executable was used.

SHA-256 receipt (the private output log includes the GPU preflight line):

| Artifact | SHA-256 |
|---|---|
| Candidate source archive | `3cc0484b20d555301946c6491b5e32d99113545f332fa152f5e88691a5421e8b` |
| V46 release source archive | `7b7f565058765536a69ae468c71bc1394054420a246bc06fe9635cea31463f65` |
| `mirap_public.py` | `987e7c18f69e54540c5564945a8624b9cd5554e32aeaa62f3531e870fc66b4d3` |
| `mirap_public.cu` | `775afbc6a1faedea4866f164a2f5345807ca3980484f7c95f1b307e0d4b3d434` |
| `probes.xyz` | `bb9a09dbfe9f2d464513a5d81b9eda42c55a739432e88d8d9d3d4703b77f95c4` |
| `descriptors.tsv` | `fad07c7385addc191ab115412bba718049ca328d43af65bb36bc6bee8d9a0f25` |
| `folded.bin` | `d87ffa16bf87fd78a99cbf3521f650d42597aac00dba1daf8b4f7a955e78787a` |
| `mirap_public` | `99f2db66164e4c9de8b311ec9255bafe72c7988259b5353720a3aed6af6555ea` |
| `mirap_public.out` | `202aa1ca41da8a408155b40f50c48cb8b46451519a975a4c5a560da5f9bc7874` |
