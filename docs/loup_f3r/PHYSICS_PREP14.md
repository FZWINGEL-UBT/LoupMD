# Pre-P14 site joint V42 versus fresh V35: small-cell conservation

**HOLD.** V42 stayed within 0.020 meV/atom on 5/6 starts through 200 fs, but **0/6 passed at 10 ps**. The matched V35 control stayed within the limit on 6/6 through 200 fs and passed only STO-40 seed 44 at 10 ps. All 24 numerical and contact checks passed. This is a physical excursion failure, not a derivative or symmetry check failure.

## Every-step measurements

Signed physical PE+KE change per atom at maximum absolute excursion (meV/atom @ step). The first 200 fs are a prefix of each undamped 10 ps trajectory. First over is the first step with absolute change above 0.020. Fit suffixes are training seeds; every start used velocity seed 42. The B0 controls were refitted for this experiment, not borrowed from [V40](PHYSICS_JOINT.md) or [V41](PHYSICS_SCALAR.md).

| Fit | Cell | Through 200 fs | Through 10 ps | First over |
|---|---|---:|---:|---:|
| B0-42 | STO-40 | −0.005296 @191 | −0.026586556 @4094 | 2143 |
| P-42 | STO-40 | **−0.025556 @130** | −0.025555985 @130 | 107 |
| B0-42 | Si12O4 | −0.006863 @115 | −0.15830497 @1170 | 1105 |
| P-42 | Si12O4 | −0.003856 @27 | −0.11514664 @6186 | 940 |
| B0-43 | STO-40 | +0.002744 @176 | −0.081579663 @6903 | 378 |
| P-43 | STO-40 | +0.005246 @168 | −0.11653607 @593 | 238 |
| B0-43 | Si12O4 | −0.012612 @167 | −0.17173815 @4210 | 361 |
| P-43 | Si12O4 | −0.008887 @187 | +0.33046377 @4173 | 487 |
| B0-44 | STO-40 | +0.002342 @87 | +0.003580404 @5024 | — |
| P-44 | STO-40 | +0.002416 @42 | +0.023578230 @6234 | 727 |
| B0-44 | Si12O4 | −0.010373 @84 | −0.065058197 @5732 | 1537 |
| P-44 | Si12O4 | −0.014991 @97 | −0.10854326 @7964 | 1034 |

**Final energy would miss all eleven failures.** Sampling every 250 steps would miss four: both B0-42 starts and P-42/P-44 STO. P-42 STO first crossed at −0.021888042 meV/atom at 107 fs. Its largest excursion occurred before the first 250-step report. P-43 Si12O4 reached 2,448 K from a 300 K start; its final change was just −0.013516116 meV/atom. No start was discarded.

## Why did P-42 STO cross at 107 fs?

**The FP64 path term alone exceeded the limit.** At step 107, the physical change was −0.021888041521 meV/atom: path −0.021872503572, kick +0.000001484047 and readout −0.000017021996. Thus the crossing does not require the measured FP32 force or energy discrepancy. Here `path` is the change in FP64 potential plus FP64 impulse work evaluated on the *actual* native positions and velocities. It is not a trajectory integrated in FP64 or a replacement for the physical energy.

Signed terms in meV/atom at each run's own absolute physical peak through 200 fs; closure is the maximum absolute residual over all endpoints.

| STO-40 | Step | Physical | FP64 path | Kick | Readout | Max closure |
|---|---:|---:|---:|---:|---:|---:|
| P-42 | 130 | −0.0255559850 | −0.0255231009 | +1.14738e−6 | −3.40315e−5 | 5.72e−14 |
| B0-42 | 191 | −0.0052956012 | −0.0052816912 | +2.65939e−6 | −1.65694e−5 | 7.48e−14 |
| P-42, amplitudes zero | 129 | −0.0258665379 | −0.0258350341 | +7.55794e−8 | −3.15794e−5 | 8.37e−14 |

**Muting the learned site residual did not remove the failure.** The muted run first crossed at step 106. Only the four EMA amplitudes were set to zero (32 bytes at offset 11,107,520, the start of the final 964 doubles). All other bytes were identical to P-42. The copy passed nominal and 0.8 Å checks. This tests the direct effect at fixed fitted weights, not how the shared weights would have trained without the branch. B0-42 is a separate fit.

On the same guarded workstation and pin, build `make -C tools/loup_f_md ARCH=sm_89 NVCC=/path/to/nvcc oracle-work` and run `oracle_work "$ckpt" matpes "$sto40" 42 200 verlet`. In an isolated [oracle_work.cu](../../tools/loup_f_md/oracle_work.cu) copy, set `o.every=1` and print the `work` row every step instead of every 1,000; only reporting changed. All 201 printed `nve` rows matched exactly for each run: original 10 ps prefixes for P-42 and B0-42, separate 200-step native driver for the mute. No long-run decision changes. Work logs and checksums are in `attribution/` under the receipt directory below, `receipt.sha256` SHA-256 `f23ba7b88c1424a475dd1b991162b7f40071099e71a549a765f9cd6fd88bc5e4`.

## Checks and reproduction

Both initial cells and both 0.8 Å perturbations passed for each EMA. Maximum absolute differences against Gate 1 FP64 were 5.1396e−8 eV/atom energy, 1.3921e−7 eV/Å force RMS, 1.4232e−8 eV/Å³ stress, 1.103e−8 eV/Å net force per atom and 2.3472e−8 eV/Å signed bias. Maximum discrepancies against FP64 energy differences were 5.41017e−7 eV/Å for the largest reference force component and 1.42348e−8 eV/Å³ across six stresses. Both rotation and reflection passed.

Use the [paired build and checks](PHYSICS_JOINT.md#reproduction) at `27631295837f4ecd09a4d9ff91a757e8063f4026` for both arms. Guarded leeloo RTX 4000 Ada, driver 595.99.02, CUDA 13.2.86 `sm_89`, executable SHA-256 `5059222141b3f014671125ec05f1c5eabacc2b6dee78ae8dbfaf5643bd837073`. Verify `loup-f3r-v42/runs/{B0,P}-{42,43,44}/final.loupf` against `fit.json` and `epoch-4.loupf`. Terminal SHA-256 prefixes in seed order: B0 `0c240418f39b`, `2377abb76e3e`, `b39e4548b690`; P `9d531049e277`, `eaf700b25fa2`, `9258cfe1b287`. Verified `LOUPFV35` / `LOUPFV42`, `[S1] Site joint=0` / `1`, and both `[S2]` joint switches off in both arms.

After nominal and contact checks, run only the original frame for dynamics inside the workstation guard:

```bash
build/loup_f_md/sm_89/loup_f_md --ckpt "$ckpt" --head matpes --xyz "$xyz" --frame 0 \
  --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --skin 0.5 --steps 10000 --every 1
```

FP32 graph on. Retained all 120,012 `dE_meV_at` records, including step zero. Maxima agreed with driver summaries and exits (0 pass, 2 fail). Logs and hashes: `/mnt/homes/zwingel/loup-f3r-md/prep14-2763129583/`, `receipt.sha256` SHA-256 `f5725316756c56da2c4b0fa54686b93e2f61602df52af469848d966bd3c893f0`.
