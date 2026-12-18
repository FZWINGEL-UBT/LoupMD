# Independent TRAIN exposure check: fixed G versus rotating M5

This audit certifies **what the CPU preflight would present**, not completion of a fit, measured gradient contribution or DFT convergence. The E24 and H72 studies use the same presentation prefix; their learning-rate schedules need not match. Fit logs still have to reproduce the appropriate draw, UID and parent commitments. No validation, DEV or test labels or model predictions enter this check.

## Result

[Independent proof](rotate_audit.json) · [Per-seed strata](rotate_strata.csv). The signed preflight `c452fdd2…` passed: **452,984,832 ordered frame IDs** across the two modes, three seeds and 72 epochs. All 432 epoch, 2,592 block and 7,382 nonempty dose-histogram records reconciled for the independently observed fields. F and T were byte-identical in frame order through epoch 3; the second pass over ordinary parents starts in epoch 4.

| Eligible ordinary configurations in T | Anchor parents | Also represented in protected tail | T visits per configuration at E24 | T visits per configuration at H72 |
|---:|---:|---:|---:|---:|
| 1 | 223,844 | 397 | 7–8 | 21 or 24 |
| 2 | 8,090 | 142 | 3–4 | 10–12 |
| 3 | 1,073,202 | 2,527 | 2–3 | **7–8** |
| 4 | 169,419 | 371 | 1–2 | 5–6 |
| 5 (same configurations in F) | 1 | 0 | 1–2 | 4–5 |

The 318,088 excluded additions map to 149,634 parents found only in the protected G suffix. They never appeared in either mode. The shared denominator is **1,474,556 ordinary anchor parents**. Each 24-epoch period exposes 1,273,912 of them seven times each and 200,644 eight times each, excluding protected presentations. Thus H72 supplies 21 or 24 ordinary slots per parent. For all **3,219,606 triplet configurations per seed**, T at H72 exactly equalled that parent's F anchor exposure at E24; the proof checks the individual identity, not merely the range. The strata CSV uses T's eligible multiplicity `k` for both modes. `T_all_equal_F24` counts parents whose **every** T sibling at the named horizon matched that parent's E24 ordinary-slot count.

By E24 each seed had seen all 2,019,161 eligible F rows and all 4,681,912 eligible T rows, counting the common MatPES head and protected OMat suffix once per distinct row. Across seeds, E24 paired slots covered 304,003,071–304,014,026 sites per mode. Equal site counts do not imply identical labels or effective mass: T had 263–1,388 more sites below 0.5 eV/Å and 79,388–81,208 fewer sites at or above 5 eV/Å. The signed report includes original float32 frame-weight and weighted-site sums by source; there is no new age weight or normalizer.

## What the proof checks

Both modes reference the very same [signed M5 release](scale_audit.json), including the original MatPES labels, protected OMat suffix and frame weights. This check composes its existing byte/identity proof with the new signed native TRAIN preflight. It reads no XYZ or raw archive, uses no sampler code or RNG and does not construct an alternative stream. The preflight owns the native parser, CSR edges and rare-contact census. The independent pass checks counts, sites, force bands and weights from the committed TRAIN ledgers, not CSR edges or rare endpoints.

1. Reconstruct the MatPES head from its original TRAIN trace minus the six signed exclusions; cross-check UID, size, weight and low eligibility against G. Read the ordered OMat ledger once. Require unique UID hashes, exact `agm` plus nine digits agreeing with the UID, and matching formula, size, prototype stem and AGM tag within each eligible family. Reconstruct the complete parent-ID array and reverse low-pool ordering and require the native input commitment.
2. Compare the signed little-endian uint32 TRAIN ordinals pairwise, in final presentation order. Every epoch must include all 315,276 MatPES frames, 65,536 distinct extra low-eligible frames, the same 229,325 protected OMat frames and 438,439 distinct ordinary OMat parents. Require the exact same fixed rows and ordinary parent at each slot across modes. Recompute the native draw, UID, parent, low-replay and slot hashes, atom counts and batch peaks, distinct counts, per-block masses and every visit histogram, including **zero-dose** eligible siblings in F. A protected-only addition is excluded, not a zero-dose member of the common population.
3. Check every ordinary-slot prefix inside each 24-epoch period: parent presentation counts must differ by at most one. Store the first period's exact slots and compare each later period by position, not just by hash or marginal counts. Track configuration visits continuously through both boundaries. Each family starts on its first G row, must exhaust its siblings before reuse and cannot repeat an adjacent configuration if another is available. The sole five-G-row family must match configuration by configuration across arms.
4. Check per-parent cumulative presentations at 24, 48 and 72 epochs. A triplet has one ordinary G row and two eligible additions. For **each** such parent and seed, each T sibling at H72 must have exactly the F anchor's E24 visit count. This deliberately does not equate optimizer age, force distributions, frame weights or total work. A separate protected sibling is never part of that triplet.

## Reproduction

Use a spare authorized CPU workstation with the immutable NFS corpus and signed preflight, one CPU thread, no GPU, a private build directory and all caches under `/mnt/homes/zwingel`. Run `tools/loup_f3r_data/rotate_audit.py PROOF_SHA256` with the signed `loup-f3r-rotate-proof/proof.json` digest and `OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''`. The verifier uses only Python's standard library and an isolated C++17 executable with libcrypto. Negative controls cover malformed or mismatched identities, changing size/formula/prototype, illegal first configurations, mismatched parent and special-family slots, repeated siblings with correct total histograms, and reuse at a cycle boundary. Only a fresh `loup-f3r-rotate-audit-v1` destination is accepted; integer streams remain private. No prior proof or dataset is changed.
