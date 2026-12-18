# Using and rebuilding the F3R scale datasets

**Use M3 or M5 for more configurations of known parents. Use X3 for a separate, equal-frame comparison with dynamics.** These private TRAIN sets retain every [guarded G](CURATION.md) row, label, weight and head. They use original periodic DFT labels, not synthetic labels, teacher predictions or interpolated trajectory steps. Sources: [OMat24](https://arxiv.org/abs/2410.12771) TRAIN (CC BY 4.0) and unchanged [MatPES PBE v2025.3](https://arxiv.org/abs/2503.04070) (BSD-3-Clause). Data admission is not model qualification or permission to train.

## Read the released data

On the authorized workstation, paths below are relative to `/mnt/homes/zwingel`. Git contains receipts, not XYZ, private identities or raw archives. Check the three manifests against these independent SHA-256 pins **before** trusting paths. Stop on any mismatch.

```bash
set -euo pipefail
C=/mnt/homes/zwingel
P=$C/environments/mace_cueq_latest/bin/python
S=$C/loup-f3r-scale-v1
DYN=$C/loup-f3r-dynamics-v1
X=$C/loup-f3r-x3-v1
M=cf9e3c0c78883fbf68079a4d7107e57500901b1b7148a6bb4cc48c2d79e3c7a4
R=a5d608eead0ff1c10373c15b688551283455a0bcde1a43fede22fd1e7aa61912
X3=5616580e35f42fc32c7b96458a58e2412764d632c0dc18a18b5970cd4e68d0af
pin() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
pin "$M" "$S/manifest.json"
pin "$R" "$DYN/release.json"
pin "$X3" "$X/manifest.json"
```

Those three short checks authenticate metadata only. For a full read, verify each listed file's bytes and SHA-256, including link targets and indices. This CPU-only example also prints the native TRAIN arguments in order; it does not start a fit.

```bash
"$P" -B -c '
import hashlib, json, pathlib, sys
for arg in sys.argv[1:]:
    p = pathlib.Path(arg); m = json.loads(p.read_bytes())
    for name, spec in m["files"].items():
        file = p.parent / name
        h = hashlib.sha256()
        with file.open("rb") as f:
            while block := f.read(4 << 20): h.update(block)
        if file.stat().st_size != spec["bytes"] or h.hexdigest() != spec["sha256"]:
            raise SystemExit(f"wrong payload: {file}")
    if p.name == "release.json": continue  # tranche, not a third head
    for arm, tier in m.get("tiers", {"X3": m}).items():
        print(arm, "--train-head", f"matpes={p.parent}/matpes.xyz")
        for name in tier["omat_order"]: print("--train-head", f"omat24={p.parent/name}")
' "$S/manifest.json" "$DYN/release.json" "$X/manifest.json"
```

Read `matpes.xyz` first (head 0, 315,276 frames), then append each file below to **one** OMat24 head (1). Preserve the 83-species vocabulary and the final 229,325 protected rows. Do not glob, reorder, recompute weights or concatenate all three releases.

| Arm | Directory | OMat24 files in order | Total frames | Sites | Low sites | High sites |
|---|---|---|---:|---:|---:|---:|
| G reference | `$S` | `ordinary.xyz`, `protected.xyz` | 2,019,161 | 26,522,928 | 3,376,816 | 5,046,755 |
| M3 | `$S` | `ordinary.xyz`, `add3.xyz`, `protected.xyz` | 3,000,000 | 40,031,043 | 4,309,410 | 7,990,745 |
| M5 | `$S` | `ordinary.xyz`, `add3.xyz`, `add5.xyz`, `protected.xyz` | 5,000,000 | 67,536,061 | 6,215,732 | 13,965,704 |
| X3 | `$X` | `ordinary.xyz`, `add3_prefix.xyz`, `dynamic.xyz`, `protected.xyz` | 3,000,000 | 40,803,508 | 4,898,730 | 7,750,815 |

Low/high count available sites with force norm **<0.5 / ≥5 eV/Å**, not presentations or rare endpoints. For the actual sampler and native arguments see [M3/M5](SCALE_E24.md) ([argv](scale_frozen.json)), [X3](X3_E24.md) ([argv](x3_frozen.json)) and the [fixed exposure diagnostic](SCALE_GAP.md).

- [Static manifest](../../tools/loup_f3r_data/scale_release.json): `index.csv` covers **all M5 OMat24** rows, zero-based; offsets are file-local. For M3 skip `add5.xyz`, not the protected suffix. The 980,839 and 2,000,000 additions are fresh 241018 `rattled-{300,500,1000}-subsampled` draws in parent rounds, preferring less represented temperatures. M3 adds one per parent; M5 adds at most three per parent across 1,400,345 parents.
- [Dynamics manifest](../../tools/loup_f3r_data/dynamic_release.json): `$DYN/index.csv` and `lineage.csv` describe `dynamic.xyz` locally. One frame per trajectory and parent: 49,486 AIMD and 34,485 relaxations from cached 241018/251210 TRAIN. [X3 manifest](../../tools/loup_f3r_data/dynamic_x3.json): its index describes **five segments**, not individual frames. Keep the first 896,868 M3 additions and replace the remaining 83,971 with this tranche in order, never append it to M3. These are ordinary rows, not protected. Versus M3: +589,320 low and −239,930 high sites, with 9,936 incoming cells above 64 sites.
- [Cell counts](../../tools/loup_f3r_data/scale_sizes.json): all 1,638,349 G static OMat24 rows already had ≥10 sites **before** the new vetoes. Neither static increment adds a 2–9-site cell. Both tiers retain 230,899 such MatPES and 31,660 protected OMat24 trajectory frames. This does not describe the unfiltered archives.

## What the boundary permits

[REPEATS](REPEATS.md) and [the earlier acquisition screen](DATA.md#acquisition-zero-new-structures-released) asked about full-history novelty. The [scale boundary](SCALE_BOUNDARY.md) instead permits interpolation: a TRAIN-only historical encounter is not itself a holdout. Static eligibility requires the **same active G static AGM, reduced formula, site count, prototype stem and tag**, plus fresh key, UID and geometry. A reduced formula gives the simplest integer ratio of elements, not a structure ID. No new static parents or formulas enter M3/M5. X3 has 32,597 authorized repeats and 51,374 parents absent from G with formulas also absent from G (50,696 distinct). This is not global or prototype novelty.

Evaluation, query, lock, reserve and benchmark exclusions still apply to additions. The [public metadata overlay](scale_overlay.json) only removes candidates. All 214,722 benchmark IDs are blocked; one formula remains unknown (`agm002135948`). G retains historical overlaps. No benchmark-wide disjointness claim follows.

## Private producer replay — only with separate approval

Use the above variable definitions and `pin` function, **not** the consumer checks before publication. Start in the reviewed checkout on an isolated authorized Linux workstation with the same absolute cache layout, [pinned CPU stack](../../tools/loup_f_gate1/prepare_million.py), g++, assertions enabled, adequate free RAM and disk, and an agreed CPU slot. Require the original G files and index, private exclusion sidecars, and 1,408 signed TRAIN LMDBs under `$C/loup-f-balance/data/raw`. No downloads, quarantined members, held labels or GPU. The producer uses fixed names: **do not run on the populated shared cache, move an existing release or overwrite it**.

```bash
umask 077
ulimit -c 0
D=$PWD/tools/loup_f3r_data
W=$C/loup-f3r-scale-work-v1
B=670bdbbcdec803feb0224dcb5407b76598813792a90c9aed0598e6ea41b82456
O=3e9a5a7623232b9b1a74cba08dad20c09adda86becde883cfc3d6ecfea83cae6
pin "$B" "$C/loup-f3r-scale-boundary-v1/boundary.json"
pin "$O" "$C/loup-f3r-scale-overlay-v1/manifest.json"
pin f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6 "$C/loup-f3r-curated-v1/curation.json"
pin c9b65650e64e94e41b17c093a28dfc14f03add146ab199e5b75a3242c69b4430 "$C/loup-f3r-integrity/v1/frames.csv"
pin a3a6e560473cd86456d111abc5e0b4102ee5ed8cc6bec05ab3d6015dce1fa7cd "$C/loup-f-million/data/members.json"
for path in "$W" "$S"; do if [[ -e $path || -L $path ]]; then exit 1; fi; done
mkdir -m 700 "$W" "$W/tmp" "$W/cache"
export HOME=$C TMPDIR=$W XDG_CACHE_HOME=$W/cache PYTHONPATH=$C/loup-f-qualify/Prototype/site
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { nice -n 10 "$P" -B "$D/$1.py" "${@:2}"; }
run scale.test
run scale_base
run scale_scan "$B" --pilot 4 --workers 4
run scale_scan "$B" --workers 16
run scale_draw "$O"
pin 01921f9c832127c7b571b2e17a80918923cd874a47fb3347f06aef07f5e467be "$W/draw.json"
run scale_project "$O"  # separate metadata-only counts, never TRAIN
run scale_materialize "$B" --pilot 2 --workers 2
run scale_materialize "$B" --workers 16
run scale_release "$O"
pin "$M" "$S/manifest.json"
run scale_sizes "$M"
```

Only scan and materialization resume from matching per-member receipts. Stop on a changed digest. Require the [independent static audit](scale_audit.json) before use. For the optional companion, follow [private dynamics replay](DYNAMICS.md#private-replay) through `dynamic_release.py`, then require the [dynamic](scale_dynamic_audit.json) and [native](dynamic_native.json) proofs **before** `dynamic_x3.py`. Require the [X3 audit](scale_x3_audit.json) afterwards. [Independent replay commands](SCALE_BOUNDARY.md#independent-proof-and-replay) use fresh destinations. Training and evaluation require separate approvals.

```bash
pin e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a "$C/loup-f3r-scale-audit-v1/audit.json"
# Optional, after dynamic publication and both checks:
pin "$R" "$DYN/release.json"
pin fbbf8a2958bc1b6f972daa955ff5d8c503cb6a75abbef86e146fe269478767b1 "$C/loup-f3r-dynamics-audit-v1/audit.json"
pin f08a4fc4c426f8ff0cb837422af091ba2821b0985318fc45eabbfabdf8164fe2 "$C/loup-f3r-dynamics-native-v1/native.json"
# Only after X3 publication and independent check:
pin "$X3" "$X/manifest.json"
pin 3e54488732dbe2144fe22199a5069ccbb66bd5634c46843790061b9098885857 "$C/loup-f3r-x3-audit-v1/audit.json"
```
