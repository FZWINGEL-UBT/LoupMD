# V45 numerical acceptance

The [high-order checker](../../tools/loup_f3r_screen/high_check.cu) tests the new site map, not the accuracy of the potential or the safety of a trajectory. It uses the same [physical and derivative criteria](ACE_CHECKS.md) as V44. The V44 control must still pass on the candidate build; earlier signed measurements remain distinct.

## Predeclared gates

* For seeds 42–44 check B→C at epoch zero: identical live/EMA prefix, species, angular support, head order, E0 and normalization; zero high mixer. Compare the FP64 learned residual on the odd periodic seven-atom fixture (including self images), STO-40 and Si12O4 at nominal and 0.8 Å contacts. Require absolute total energy difference <1e-11 eV, maximum component force <1e-11 eV/Å, virial <1e-11 eV, stress <1e-11 eV/Å³ (virial divided by volume). On the nominal odd cell the high chemistry gradients must be exactly zero and high mixer norms finite and positive for each of the E, F and S objectives. Signs follow the native virial convention; maxima are absolute. No E0 or core subtraction in the comparison.
* After a short native fit, directly reconstruct both higher tensors by polarizing the homogeneous extensions of the l=3,4 edge harmonics and verify the bases are isometric. Contract full 27- and 81-component Cartesian arrays rather than the kernel's sparse couplings. P = STF(2HH + √(75/28)OO) contracts all but one index per tensor. M = STF((QR+RQ)/2). Check all gated products within 1e-11, and agreement within 1e-11 at the 80-component pre-exchange input after removing each mixer family or the entire high mixer. Every reachable mute must change both input and force by >1e-10; inaccessible fields must be exactly zero and their mute must leave E/F/W and input unchanged within 1e-11.
* A synthetic density control injects opposite cubic l=4 components (sum over the three positive Cartesian axes) with all lower components zero. The actual legacy 80 Gram/Gaunt inputs and 128 low-order products must be unchanged within 1e-13; only the cubic HHH scalar may respond. Require peak >1e-5, oddness error and Cartesian error <1e-11 and peak non-HHH signal <1e-13. This is a local representation witness, **not** an asserted pair of realizable structures.
* Read center angular support from the checkpoint. The ordinary odd cell and STO-40 both contain 2/4 and 3/4 directed contacts. Require the exact absence of forbidden O/H density adjoints under an independent dense cotangent and response >1e-10 on active O and H. Si12O4 (l=3) admits only families 0, 2, 6: T:Q, P:Q, P:M. The all-l=4 seven-site variant uses Ti/Mn/Fe/Ni/Ti/Fe/Ti. A separate all-Sr (l=2) negative control allows no high signal.
* On nominal and contact cells check all six homogeneous strains, every Cartesian force on both odd cells and STO-40, and the strongest learned-force component on Si12O4. Test co-rotation, improper rotation, relabeling with an image shift, zero net force, and ZBL separately. Use the same Richardson steps, physical floors and FP32 versus FP64 signed gradient criteria as V44. For each high chemistry role and mixer family require live rank-by-rank E/F/S gradients and two independent parameter directions per reachable block. Explicitly require zero FP32 and FP64 gradients where masked. Also differentiate the shared and V44 blocks on the all-l=4 cell.

## Independent numerical result

**V45 passed.** The trained EMA came from the seed-42 32-update smoke, not a scored terminal model. The six cases per seed and signed lift gradients are in the [machine receipt](high_lift.json), SHA-256 `db5fde2be5494c001a6adb5a30e6fc48e8ed3962a88dd04649713e5fce710c57`.

| B→C at zero, seed | max total ΔE | max ΔF | max ΔW | max ΔS |
|---|---:|---:|---:|---:|
| 42 | 1.9540e-14 | 1.3323e-15 | 3.0198e-14 | 6.4646e-17 |
| 43 | 1.7764e-15 | 9.1593e-16 | 1.9540e-14 | 4.1830e-17 |
| 44 | 5.3291e-15 | 1.1657e-15 | 4.0856e-14 | 8.7462e-17 |

The 18 lifts passed. Maximum high chemistry gradient was exactly zero at lift. All nine high mixer norms were positive. In the fitted model, 1,500 directional checks against separate E, F and S loss derivatives had maximum floored relative error 8.033e-9; 804 FP32 gradient comparisons had maximum relative L2 3.214e-5 and maximum absolute mean signed error 3.827e-7. The 58 structurally inactive block checks were exactly zero. Across 374 physical derivatives the maximum floored relative errors were 3.405e-7 (learned) and 1.452e-9 (core). Peak net-force norm was 1.508e-15 eV/Å. Across 24 proper/improper or relabeled periodic checks, maximum deviations E/F/W were 3.553e-15 eV, 1.094e-14 eV/Å and 5.507e-14 eV.

The odd cell had 7 directed 2→4 and 28 directed 3→4 edges at both separations. STO-40 had 64 and 240 (241 after contact). All four direct masked adjoints were exactly zero on forbidden degrees. Active peak O/H adjoints were at least 1.316/0.158. The pure cubic sign flip left Gram/Gaunt and low products exactly unchanged; the high scalar changed by 0.729669 with zero oddness residual. Peak Cartesian and mixer-subtraction discrepancies were 3.664e-15 and 4.074e-15. All 81 mutes passed, including unavailable families. For each cut, the minimum across **reachable** cases of peak force change (eV/Å) was:

| Cut | All | T:Q | D:R | P:Q | HHH | T:D | D:M | P:M | P:D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cases | 8 | 8 | 6 | 8 | 6 | 6 | 6 | 8 | 6 |
| Min peak | 0.05615 | 0.01794 | 0.003558 | 0.03564 | 0.003218 | 0.004358 | 0.0002160 | 0.003300 | 0.007966 |

## Reproduction

Native release: `7f46f5007c9b6231160b0e00c54768690d79ae02`. The release manifest reports the same 57 source inputs as the candidate tested here. The lift receipt's `source` is the candidate archive digest, not the final `source.tar` digest (`603f1e4739ff7c11a1283e6623214adc1a2291a4f7c1a80debd7d7bbf63fc9fc`).

18 December 2026, 14:39 CET, coraline, RTX A4000 sm86, guarded after a direct device handoff. NVCC build on murphy with `NVCC_CCBIN=/usr/bin/g++` against candidate archive SHA-256 `3622225f1eb9efb79b9052a265b3a4a029abdc1cfe0c92f4c7372d374dd33c84`. Offline register counts (forward/reverse) for the high product kernels: FP32 56/96, dual FP32 128/168, FP64 110/168, dual FP64 246/255. The dual FP64 reverse verification kernel used 392 stack bytes; the other seven reported zero. No timing conclusion.

The recompiled V44 checker passed the unchanged gates on the same candidate at 14:41 CET. The archived V44 EMA yielded 444/444 parameter probes (maximum 1.548e-9) and 276/276 FP32 comparisons (maximum relative L2 1.498e-5). Legacy binary SHA-256 `ea62257a2dfe745e35505f8a5b068f465e1af660e74d3fdaff65223670cb0965`, legacy log `0535c60c412f07c0661f9a8744d47706d4c6042695b7d8f3068041b99aec188d`. The V45 binary and log digests are recorded in the lift receipt.

The exact build inputs, proofs and logs are under `/mnt/homes/zwingel/loup-f3r-check/high45` (suffix `-b` is the sm86 build, not a model name). Use a new private directory with the source archive, both checkers and their shared header. Set HOME, TMPDIR and caches inside that directory. Run only on a released workstation; the two probes use separate fresh idle guards.

```bash
set -euo pipefail
C=/mnt/homes/zwingel
TC=$C/benchmark-loup-20261112/prefix/toolchain
export NVCC_CCBIN=/usr/bin/g++ LD_LIBRARY_PATH=$TC/lib PYTHONDONTWRITEBYTECODE=1
args=(-O3 -std=c++17 -arch=sm_86 --expt-relaxed-constexpr -Iinclude -Isrc -DLOUPF_F64)
"$TC/bin/nvcc" "${args[@]}" tools/loup_f3r_screen/high_check.cu -ldl -o high-b
"$TC/bin/nvcc" "${args[@]}" tools/loup_f3r_screen/ace_check.cu -ldl -o legacy-b
source "$C/loup-f-experts/exp1/guard_idle.sh"
probe() (
  loupf_scale_setup "$PWD/gate-$1"
  export LOUP_CACHE_DIR=$LOUPF_SCRATCH/plan
  mkdir "$LOUP_CACHE_DIR"
  guard_idle_once || exit 75
  python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "./$@"
)
K=$C/loup-f3r-kernel
B=$K/backbone44/qa
H=$K/backbone45/qa
xyz=("$C/loup-f-experts/exp1/sto-40.xyz" "$C/loup-f-tensor/sy1/panel/Si12O4.xyz")
probe high-b "$B/B/epoch-0.loupf" "$H/C/epoch-0.loupf" \
  "$B/seed43/epoch-0.loupf" "$H/seed43/epoch-0.loupf" \
  "$B/seed44/epoch-0.loupf" "$H/seed44/epoch-0.loupf" "$H/C/final.loupf" "${xyz[@]}"
probe legacy-b "$C/loup-f3r-curated-e24/runs/G-42/epoch-0.loupf" \
  "$B/B/epoch-0.loupf" "$B/B/final.loupf" "${xyz[@]}"
```
