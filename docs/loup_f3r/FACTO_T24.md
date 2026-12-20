# FACTO-S reconstruction: mixed C-only T24 protocol

## Scope and contrasts

This diagnostic concerns a **native reconstruction**, not official FACTO weights or a reproduction of the published training corpus. The target is the five-block S architecture from [Liu et al., arXiv:2611.03276v2, §2.1, §4.1 and Table A1](https://arxiv.org/abs/2611.03276v2), width 384, order 3, channels 128/64/32/16, 32 Gaussians and a 6 Å cutoff. No ACKS2. Only the Eq. 12 linear readout, species scale and offset are source-specific. The independent nested single-head C/P comparison cannot substitute for this mixed test.

**Primary:** F−M (V47), especially general and rare forces. **Secondary:** F−B (V44), especially low-force transfer, and F−S (V46) across the full comparison. Report every contrast, all seeds and original endpoints. Negative error differences favor F. This is neither a promotion decision nor a claim of superiority at equal time: names such as “S” do not imply equal computational cost. The controls are historical; release, hardware, allocation, initialization and architecture differences remain. No official-model ranking or new test-set claim.

## Fixed controls before any fit

* Reuse [M](MEDIUM_T24.md), [S](MT.md) and [B](ROTATE.md) T24 C terminals. Preserve seed 42 on trillian, 43 on leto, 44 on leeloo (historical S44 ran on leto). No additional controls, P, extra horizon, time cut, tuning or selection. Only `FT-42`, `FT-43`, `FT-44` may train, independently from the original G V42 epoch-zero anchors. Only the terminal EMA at **98,304 updates** may be evaluated, after all three training signatures and explicit independent device releases. No peeking at partial scores. No replacement or stitched state on interruption.
* The [CPU controls](facto_e24_controls.json) preserve every M training token except the binary path and `--mirap-m 1` → `--facto-s 1`. Unchanged C objective, 1/20/100 E/F/stress, 12 force sites, clip 1, centered blocked SOAP refresh 32, warm cosine .003→.0001, EMA .98. Each of 24 epochs has 1,048,576 presentations at batch 256: 315,276 MatPES base, 65,536 low replay, 229,325 protected OMat and 438,439 rotating ordinary slots. Match ordered draw and parent hashes, inputs, 25,165,824 total presentations, atoms and the **6 Å CSR** counters against M and S. No MIRAP 5 Å angular mask or eligible-set statistics assigned to F. B's geometry differs.
* Require native LOUPFV48 (2,640-byte configuration, `facto_s=1`, previous variants disabled), kind 7, fixed core `zbl=4`, and the reconstruction banner. Verify the same 83-species order and both unit-weight heads, MatPES then OMat, with the original 166 E0 scalars. No S12 table. Check equal seeded live/EMA scratch tensors, shared initial readout across the two sources, species scales one and offsets zero, and actual movement of both source readouts and the shared network. Require independent native controls for isolated subtraction, differentiable repulsion removed exactly once from training targets and restored exactly once to reported E/F/virial. Reject a nominally matching interface without those release checks.
* Record resource use, native training seconds, and complete process wall time separately. An admissible device must have no other compute application, zero utilization and full free VRAM on three fresh observations 10 seconds apart, a verified memory floor and a strict independent guard. Exit 75 yields immediately. No local or cloud hardware.

## Joint terminal diagnostics

1. Mixed long120 DEV: all four frozen force masks and both full heads, force-component RMSE and MAE, energy and stress, per-seed estimates and pooled residuals with the original 2,000 paired reduced-formula bootstrap resamples. Intervals condition on three fits, not an ensemble. Preserve the existing safety and physics criteria.
2. [Fixed 2,046 development–TRAIN pairs](FACTO_GAP.md): both sides, the paired gap, and changes relative to each control. Preserve the 10,000 paired-group bootstrap and shared-site prediction parity before interpretation. No rematching or new labels.
3. Technical and physical checks: six nominal and six separate 0.8 Å probes, native FP64 parity/FD for strongest force and all six strains, net and O(3). Quarantine numerical failures; no unsafe motion. For the six safe starts, use signed MatPES STO-40 and Si12O4 frame 0, FP32 graph skin 0.5 Å, 300 K initial seed 42, 1 fs Verlet, every step to 10 ps, same-run 200 fs prefixes. Require peak absolute physical PE+KE excursion ≤0.02 meV/atom on every start. Report first crossings and paired absolute peak differences vs M, B and S; no retries or recipe changes.

## Historical CPU replay

The immutable M launcher is at revision `68c7f41ea6` (`medium_t24.py` SHA-256 `f23d43cecdf925ce041f59885db20e4ad2eb3ce46e91100cd9612a3fb2e64243`). The [FACTO reader](../../tools/loup_f3r_screen/facto_t24.py) uses shared code for the T stream, not MIRAP's model reader. From the private `loup-f3r-facto-e24` sibling under `/mnt/homes/zwingel`, link the M `docs`, `capacity.csv`, `rotate_{input.bin,draw.csv,hist.csv,uptake.csv}` and `census.json`; retain the M readers (including both `*_draw.cpp` files) and put the shared `medium_t24.py` alongside `facto_t24.py`. Set `HOME` and private temporary/cache directories there. `CUDA_VISIBLE_DEVICES='' "$PY" -B tools/loup_f3r_screen/facto_t24.py controls` verifies inputs and recreates the complete M report in a new directory without changing the historical root. CPU replay reproduced both the JSON `58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f` and CSV `d3bd331523abe6bebce6c16e0ec39e482fbfef2c4c40d9f9e646f1d50319b743` byte for byte.

## Separate launch gate

Only `qa/C40` on the **final precision release** is eligible for the 40-update admission. Its trainer hash must match the released sm86 binary, not just its pathname. `qa/C` used a prerelease binary (`1ccec1cc81e6…`), and `qa/sm86C` covers only four updates. Neither substitutes for `C40`. The initial G anchor, source-specific split, command, ordered draw, work counters and head activity must still match the approved fixture.

[CPU admission](facto_e24_prepared.json) `c656917856647415863047ccd29d3566f5e0fea22497279e32cce0034dae4087` binds V48 `7e80c7090b4e51cfbcd0f86d1a8fc02f5ada2bb1` to build `1d9ccfde81898706be5d177f3464cdd2c5f92dbc68dfdb04391e43370ea22188`, `sha256sums` `386962a837901b7df5f9d5d11137212520deea2caf312d77392830d1b106ddf6`, and `qa/receipt.json` `4984b786f70fbe0c1e3eb7f7d4bd1385ddab928710bb33f66867361a5255f904`. All three independently initialized V48 checkpoints matched their G anchors' metadata, and the original source-specific weights, scales and offsets passed the initialization checks.

Trillian C40 measured **4.944148 native train seconds**, versus 0.936196 for M, using identical draw `f91657a9c83a8d2b` (10,240 structures, 125,137 atoms and 5,018,020 directed edges). All 14 monitored parameter groups changed in both live and EMA. All 277 SOAP blocks were accounted for with no guarded or excess blocks. The actual final-release checkpoint `ede37a97be52…` is calibration evidence only. Neither its learned weights nor any nested endpoint initializes an FT fit.

Historical eligibility and a frozen comparison do **not** release a GPU job. Require a signed native package, trained numerical and core checks, actual cost and memory on the [same 10,240 signed T42 TRAIN presentations](medium_e24_sample.json) at 256×40, a fitting-resource check at full allocation capacity, and explicit approval. The native release team owns that single smoke; this runner must not duplicate it. No extrapolation of the calibration to actual training results.

### Required V48 runtime for every training, scoring and MD group

Do not rely on the workstation's default loader. Use the same CUDA and C++ libraries as the native C40 release. [facto_loader.py](../../tools/loup_f3r_screen/facto_loader.py) verifies the signed trainer, force and MD binaries and the `ldd` resolution of cuBLAS, cuBLASLt, libstdc++ and libgcc for each binary. It hashes each library once per dispatch. CPU checks passed on trillian (86), leto and leeloo (89); missing or extended library paths were rejected. Check **before** the three idle observations and again **inside** the guard at dispatch, capturing both JSON records on stderr. Keep the approved environment throughout the group.

```bash
tc=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain
export PATH="$tc/bin:$PATH" LD_LIBRARY_PATH="$tc/lib" PYTHONDONTWRITEBYTECODE=1
loader="$FT/tools/loup_f3r_screen/facto_loader.py"
echo "22a842eb910a30fc2b06a0144e1054164e1e26932c8d16b07c57d2e42cc86241  $loader" | sha256sum -c - || exit 1
gate=("$PY" -B "$loader" "$sm" "$FT/src$sm")
"${gate[@]}" || exit 1
```

For the authorized command, pass `"${gate[@]}" --` immediately after `gpu_guard.py` and before the original argument list. The launcher replaces itself with that process so the guard remains its direct parent. Use one guarded invocation per group, not a separate library scan for each frame or MD start. A passing loader check does not grant device access.

The CPU capacity calculation bounds the combined primal/tangent arena at 9,809 sites plus 83 isolated species and 1,257,464 directed edges (rounded up for pair storage). This gives 10,331,122,856 bytes; adding a 3 GiB state/labels/runtime allowance gives 12.62 GiB. This is a planning allowance, not a measured high-water mark. The admission floor is 145 GiB host available and a fully idle original GPU. The shared historical reader recovered every one of the 72 S1-edge and atom counters without importing MIRAP angular masks. The 4,255,308 native parameters include 1,920 linear coefficients and two 83-species arrays per head. The final hidden 384-component bias cancels under isolated subtraction and is excluded from the group movement test.

Use the [shared checkpoint reader](../../tools/loup_f3r_screen/ceiling.py) from `52c5bb1419` (`eaf12ff1dd034604cb1b381a2f3441b4dada8a4c03068199b7b7f0c3f73c8efe`) alongside the launcher. Keep `src86`, `src89` and `source.tar` linked to the dedicated signed `loup-f3r-kernel/facto48` package, never to a control build. The release-specific SHA arguments come from independent verification. `prepare` reads but cannot launch the native calibration. `fit` must be a direct child of the owner guard after separate authorization. Save the fresh observations in `HOST.idle`, guard output in `HOST.log` and the real supervisor exit code in `HOST.exit` in this private root. No inference before `report`.

```sh
D=tools/loup_f3r_screen/facto_t24.py
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" prepare "$PIN" "$PACKAGE_SUMS" "$QA"
python3 "$GUARD" "$PY" -B "$D" fit "$PREPARED" "$SEED"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" report "$PREPARED"
```
