# CT E24: V45 terminal physics against retained RT and BT

**CT fails the predeclared physics requirement for scale despite passing all three STO-40 trajectories.** It passes 3/6 starts at both 200 fs and 10 ps, above BT’s 2/6 at 10 ps. All 12 technical controls pass, and CT lowers both median and worst absolute 10 ps peaks on both cells versus RT. However, the gate also requires no worsening of **any** of those four measures versus BT. CT misses two: the STO-40 median and the Si12O4 worst peak. Every Si12O4 start fails by 3 fs. No production promotion.

| Absolute 10 ps peak, meV/atom | RT (V42) | BT (V44) | CT (V45) | CT vs BT |
|---|---:|---:|---:|---|
| STO-40 median | 0.021020992 | 0.018117995 | 0.019217288 | worse |
| STO-40 worst | 0.022103712 | 0.020863411 | 0.01986132 | better |
| Si12O4 median | 0.65532968 | 0.54997055 | 0.52017831 | better |
| Si12O4 worst | 0.90027829 | 0.64033835 | 0.73402933 | worse |

Only CT was newly measured. RT and BT are the [signed E24 results](PHYSICS_ROTATE_E24.md), not reruns on the V45 binary. This comparison does not revise the [H72 dose result](PHYSICS_ROTATE_E72.md).

## Every-step physical energy

Signed change from initial physical PE + KE at the largest absolute excursion, meV/atom @ step (fs). First = first absolute excursion >0.02. Median = median absolute change over 10,001 endpoints **within** that trajectory. The 200 fs prefix and 10 ps gate use the same path. All six logs contain consecutive samples; each peak, final change, gate and exit status agrees with the independent reduction. Printed PE + KE differences agree with native dE within 4.38e-8 meV/atom.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Median | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---:|---|
| CT-42 / STO-40 | 0.013010918 @ 11 | — | 0.018863836 @ 7805 | 0.0044576 | 0.00042946526 | 353.4 | PASS |
| CT-43 / STO-40 | 0.011410745 @ 11 | — | 0.019217288 @ 2757 | 0.0040077 | 0.0020181428 | 375.2 | PASS |
| CT-44 / STO-40 | 0.012647741 @ 10 | — | 0.01986132 @ 6105 | 0.0041817 | 0.0029119764 | 385.5 | PASS |
| CT-42 / Si12O4 | -0.1112231 @ 169 | 3 | -0.73402933 @ 5115 | 0.1426947 | -0.11297526 | 3167.5 | FAIL |
| CT-43 / Si12O4 | -0.098768104 @ 192 | 2 | -0.52017831 @ 3702 | 0.0809402 | -0.14470241 | 3191.2 | FAIL |
| CT-44 / Si12O4 | -0.10092211 @ 33 | 2 | -0.51271265 @ 5662 | 0.0944911 | -0.22251379 | 3322.9 | FAIL |

**Early deteriorations:** at 200 fs absolute peaks worsen versus BT on STO-40 seed 44 (0.01196625 → 0.012647741) and Si12O4 seed 43 (0.098433273 → 0.098768104). Versus RT, only Si12O4 seed 44 worsens (0.097969175 → 0.10092211). The smaller early Si12O4 peak at seed 42 versus BT does not predict the worst 10 ps result: CT-42 crosses at 3 fs (−0.028434244, 365.9 K, 1.66387 Å nearest separation), then reaches −0.73402933 at 5115 fs. All Si12O4 first crossings precede heating to 1485–1625 K by 200 fs. No damping, alternate timestep, retests or FP64 path attribution.

## Numerical controls and activation

**6/6 nominal and 6/6 independent 0.8 Å perturbations passed**, with no quarantine. Native scale-dependent FP64 parity limits, the largest-force-component and six-strain comparisons with FP64 energy derivatives, and rotation/reflection checks were unchanged. Absolute maxima over CT in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 1.8643e-7 / 8.959e-7 / 9.1243e-8 | 3.817e-8 | 1.07886e-6 / 9.12183e-8 | 9.81963e-8 / 1.2057e-6 / 4.04728e-8 |
| Contact | 2.8001e-7 / 1.2294e-5 / 2.0314e-7 | 3.9086e-7 | 9.05287e-5 / 2.03136e-7 | 2.76603e-7 / 6.1718e-6 / 6.87762e-8 |

All three EMAs matched signed epoch 24 bytes (98,304 updates, 25,165,824 presentations per fit). CT used the paired BT training arguments plus `--ace-high 1`. The 778,123 shared elements of each live and EMA array matched the paired BT initialization. The additional 64 × 80 high mixer started at zero; all 64 rows were nonzero at the terminal checkpoint in both arrays. The maximum absolute EMA high-mixer entries for seeds 42–44 were 2.8591, 2.9457 and 2.4710. Signed role-block hashes changed from initialization. Native banners confirmed V45, site joint, ACE backbone and ACE high active, with angular transport and both post-P14 joint switches off.

## Reproduction and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. Source `7f46f5007c9b6231160b0e00c54768690d79ae02`, binary `/mnt/homes/zwingel/loup-f3r-kernel/backbone45/src89/build/loup_f_md/sm_89/loup_f_md`. Use the [fixed commands and fixtures](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) with `/mnt/homes/zwingel/loup-f3r-ct-e24/runs/CT-<seed>/final.loupf`. Frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42), undamped 1 fs Verlet, 10,000 steps, every step. The contact perturbation never enters motion. Verify the retained input manifest, decisions, guard logs, nominal/contact/NVE logs and exit statuses in `/mnt/homes/zwingel/loup-f3r-md/ct-e24/` with `sha256sum --check receipt.sha256`.

```text
43d2752c19b98634d9d7b3a165180d0f5380bf5f1aec1bad5b6968f0b9a0ceb3  receipt.sha256
4acd21c40dd7b7cd32dd12a0400e131cd0a77b0da6f808e0d06fa1c69689a2cc  physics.json
c17db4ace20edc900918bde8a3a3cc024700f460f45218f1a89b5942e649cb36  manifest.json
48a404fc501a22336bec31a2a1c0b99760b9c7de687cac26d3374916a27d105f  retained RT/BT physics.json
75d038d5737ae6912d6b8259a2f436a6565ccd99c4905291d998db92d6afffe0  results/ct_e24.json
17889dc82310ba9a86272c4250625f1cb90a93c3d5548c5e7f6ea93e74a15821  loup_f_md
cc1ab19fa2b550093f68843a5d70b690f8194208548bf71dafc2c2f4de3e3566  CT-42
1c679e52a396726e7d841214b11742046e241a0fd2a48c5f4b6b0b045239ef24  CT-43
308a86481fa93739a523dfd1790c2d27fbe0993534411cf3692506a79add0740  CT-44
```
