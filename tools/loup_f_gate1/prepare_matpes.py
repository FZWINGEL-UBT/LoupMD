#!/usr/bin/env python3
"""Stage a small, pinned MatPES PBE slice (Ti-O chemistry preferred) as ASE extxyz.

Source: Hugging Face dataset `materialyze/matpes`, config `pbe` (v2025.3,
parquet distribution), fetched row-by-row through the HF datasets-server
`/rows` API — no bulk download, no credentials, no license click-through
(repo card: gated=False, license BSD-3-Clause).

Units/conventions (HF dataset card, README "units" section):
  positions  Angstrom, forces eV/Angstrom, energy eV,
  stress     6-vector of RAW VASP kbar in Voigt order (xx, yy, zz, yz, xz, xy).

ASE stress conversion (eV/Angstrom^3, stress = -pressure tensor):
  1 kbar = 0.1 GPa and 1 eV/Angstrom^3 = 160.2176634 GPa, with the ASE sign
  flip stress_ASE = -P_VASP, i.e. multiply the raw kbar 6-vector by
  -0.1/160.2176634, Voigt order unchanged. Self-checked below against the
  known hydrostatic case (-1000 kbar -> +0.6241509... eV/Angstrom^3).

Dataset citation: Kaplan et al., "MatPES: A foundational potential energy
surface dataset for materials", arXiv:2503.04070 (2025). Please cite it
whenever these structures are used.

Modes:
  rows (default)  Datasets-server /rows API pages (no credentials). NOTE: the
                  API rate-limits (HTTP 429) after a few dozen pages; the
                  fetcher backs off but large scans are slow — prefer
                  --parquet when a full deterministic scan is needed.
  --parquet       Download the pinned pbe/{train,validation}.parquet at
                  PINNED_SHA (524 MB + 29 MB) into --raw-dir and filter with
                  pyarrow (optional dependency: `pip install pyarrow`).
                  Same tier selection, same outputs.

Selection (deterministic, reproducible):
  Scan `train`/`validation` rows in file order (offsets 0, 100, 200, ...)
  and classify each row's `chemsys`:
    tier 1: chemsys == "O-Sr-Ti"          (SrTiO3, spans teacher elements)
    tier 2: chemsys == "O-Ti"             (binary Ti-O)
    tier 3: Ti and O both in chemsys elements
  Take tier-1 rows first, then tier-2, then tier-3, up to the requested
  counts. Scanning stops early once tier 1 alone fills a quota, or at the
  --max-scan cap. Selected rows are recorded (offset + matpes_id) in
  provenance.json so the slice is exactly reproducible.

Outputs (never write into the repo — point --outdir at scratch/NFS):
  train.xyz, validation.xyz   ASE extxyz (energy/forces eV,eV/A; stress eV/A^3)
  provenance.json             source pin, units, conversion test, selection log

Stdlib only (urllib/json/hashlib). No model code, no PyTorch.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "materialyze/matpes"
CONFIG = "pbe"  # PBE only — never mix with the r2scan config.
PINNED_SHA = "d989f232ca2cf792b2aecdfa5d0086a81bc71f20"  # HF repo sha probed 2026-12-15 (v2025.3)
REVISION_TAG = "v2025.3"
KBAR_TO_EV_A3 = -0.1 / 160.2176634  #sign flip included; Voigt order unchanged
ROWS_URL = "https://datasets-server.huggingface.co/rows"
API_URL = "https://huggingface.co/api/datasets/materialyze/matpes"


def stress_kbar_to_ase(s6):
    return [float(s) * KBAR_TO_EV_A3 for s in s6]


def selftest_stress_conversion():
    # Known tensor: hydrostatic VASP pressure -1000 kbar on every diagonal.
    out = stress_kbar_to_ase([-1000.0, -1000.0, -1000.0, 0.0, 0.0, 0.0])
    expect = 1000.0 * 0.1 / 160.2176634  # +0.6241509... eV/A^3 (100 GPa)
    assert abs(out[0] - expect) < 1e-12 and abs(out[1] - expect) < 1e-12
    assert abs(out[2] - expect) < 1e-12 and out[3:] == [0.0, 0.0, 0.0]
    return expect


def fetch_json(url, retries=6):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "loup-f-gate1-prepare-matpes/1.0"})
            with urllib.request.urlopen(req, timeout=120) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:  # datasets-server rate limit: back off hard
                time.sleep(15.0 * (attempt + 1))
            else:
                time.sleep(2.0 * (attempt + 1))
        except Exception as exc:  # network hiccup: retry the identical request
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"fetch failed after {retries} tries: {url}: {last}")


def tier_of(chemsys):
    elems = chemsys.split("-")
    if chemsys == "O-Sr-Ti":
        return 1
    if chemsys == "O-Ti":
        return 2
    if "Ti" in elems and "O" in elems:
        return 3
    return None


def geom_hash(row):
    h = hashlib.sha256()
    h.update(",".join(row["species"]).encode())
    for p in row["positions"]:
        h.update(",".join(f"{v:.6f}" for v in p).encode())
    return h.hexdigest()


def scan_split(split, quota, max_scan, page=100, sleep_s=0.05, tier_order=(1, 2, 3)):
    """Return (selected [(offset,row)], tier_counts, rows_scanned, num_rows_total)."""
    tiers = {1: [], 2: [], 3: []}
    seen_ids, seen_hashes = set(), set()
    offset, scanned, total = 0, 0, None
    while offset < max_scan:
        qs = urllib.parse.urlencode(
            {"dataset": REPO, "config": CONFIG, "split": split, "offset": offset, "length": page}
        )
        data = fetch_json(f"{ROWS_URL}?{qs}")
        total = data.get("num_rows_total")
        rows = data.get("rows", [])
        if not rows:
            break
        for idx, item in enumerate(rows):
            row = item["row"]
            scanned += 1
            t = tier_of(row["chemsys"])
            if t is None or len(tiers[t]) >= quota:
                continue
            if row.get("functional") not in (None, "PBE"):
                continue
            if row["matpes_id"] in seen_ids:
                continue
            gh = geom_hash(row)
            if gh in seen_hashes:
                continue
            seen_ids.add(row["matpes_id"])
            seen_hashes.add(gh)
            tiers[t].append((offset + idx, row))
        if len(tiers[tier_order[0]]) >= quota:
            break
        offset += page
        if sleep_s:
            time.sleep(sleep_s)
    selected = []
    for t in tier_order:
        selected.extend(tiers[t][: quota - len(selected)])
        if len(selected) >= quota:
            break
    return selected, {t: len(v) for t, v in tiers.items()}, scanned, total


def download_file(url, dest):
    import os
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"exists: {dest} ({os.path.getsize(dest)} bytes)", flush=True)
        return
    req = urllib.request.Request(url, headers={"User-Agent": "loup-f-gate1-prepare-matpes/1.0"})
    n = 0
    with urllib.request.urlopen(req, timeout=600) as fh, open(dest, "wb") as out:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            n += len(chunk)
            if n % (50 << 20) < (1 << 20):
                print(f"  {n >> 20} MiB ...", flush=True)
    print(f"downloaded {url} -> {dest} ({n} bytes)", flush=True)


PARQUET_COLUMNS = ["matpes_id", "functional", "mp_id", "formula_pretty", "chemsys", "nsites",
                   "lattice", "pbc", "species", "positions", "forces", "energy", "stress"]


def scan_split_parquet(split, quota, max_scan, raw_dir, tier_order=(1, 2, 3)):
    """Same tier selection as scan_split, reading the pinned parquet file."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("ERROR: --parquet needs pyarrow (`pip install pyarrow`)")
    import os
    path = os.path.join(raw_dir, f"{split}.parquet")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{PINNED_SHA}/pbe/{split}.parquet?download=true"
    download_file(url, path)
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    tiers = {1: [], 2: [], 3: []}
    seen_ids, seen_hashes = set(), set()
    scanned = 0
    for batch in pf.iter_batches(batch_size=4096, columns=PARQUET_COLUMNS):
        for row in batch.to_pylist():
            if scanned >= max_scan:
                break
            row_offset = scanned
            scanned += 1
            t = tier_of(row["chemsys"])
            if t is None or len(tiers[t]) >= quota:
                continue
            if row.get("functional") not in (None, "PBE"):
                continue
            if row["matpes_id"] in seen_ids:
                continue
            gh = geom_hash(row)
            if gh in seen_hashes:
                continue
            seen_ids.add(row["matpes_id"])
            seen_hashes.add(gh)
            tiers[t].append((row_offset, row))
        if scanned >= max_scan or len(tiers[tier_order[0]]) >= quota:
            break
    selected = []
    for t in tier_order:
        selected.extend(tiers[t][: quota - len(selected)])
        if len(selected) >= quota:
            break
    return selected, {t: len(v) for t, v in tiers.items()}, scanned, total


def row_to_extxyz(row, split):
    lattice = " ".join(repr(float(v)) for v in row["lattice"])
    stress = " ".join(f"{v:.10g}" for v in stress_kbar_to_ase(row["stress"]))
    pbc = " ".join("T" if b else "F" for b in row["pbc"])
    comment = (
        f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3 '
        f'energy={float(row["energy"])!r} stress="{stress}" '
        f'matpes_id={row["matpes_id"]} mp_id={row.get("mp_id")} '
        f'formula_pretty="{row.get("formula_pretty")}" chemsys={row["chemsys"]} '
        f'functional=PBE split={split} source={REPO}@{PINNED_SHA} pbc="{pbc}"'
    )
    lines = [str(len(row["species"])), comment]
    for sp, p, f in zip(row["species"], row["positions"], row["forces"]):
        lines.append(
            f"{sp} {float(p[0]):.8f} {float(p[1]):.8f} {float(p[2]):.8f} "
            f"{float(f[0]):.8f} {float(f[1]):.8f} {float(f[2]):.8f}"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", required=True, help="scratch/NFS output dir (not the repo)")
    ap.add_argument("--train-n", type=int, default=32)
    ap.add_argument("--valid-n", type=int, default=16)
    ap.add_argument("--max-scan-train", type=int, default=20000)
    ap.add_argument("--max-scan-valid", type=int, default=10000)
    ap.add_argument("--sleep", type=float, default=0.05, help="rows mode: delay between page fetches (s)")
    ap.add_argument("--parquet", action="store_true",
                    help="pinned-parquet mode (pyarrow required) instead of the rows API")
    ap.add_argument("--raw-dir", default="matpes-pbe-parquet",
                    help="parquet download/cache dir for --parquet mode")
    ap.add_argument("--tier-order", default="1,2,3",
                    help="chemsys preference order, e.g. '2,1,3' for pure O-Ti in both splits")
    args = ap.parse_args(argv)

    conv_test = selftest_stress_conversion()

    api = fetch_json(API_URL)
    repo_sha = api.get("sha")
    print(f"repo sha: {repo_sha} (pinned {PINNED_SHA}) gated={api.get('gated')}", flush=True)

    tier_order = tuple(int(x) for x in args.tier_order.split(","))
    prov = {
        "tier_order": list(tier_order),
        "dataset": REPO,
        "config": CONFIG,
        "revision_tag": REVISION_TAG,
        "pinned_sha": PINNED_SHA,
        "repo_sha_at_fetch": repo_sha,
        "sha_match": repo_sha == PINNED_SHA,
        "license_card": (api.get("cardData") or {}).get("license"),
        "citation": "Kaplan et al., MatPES, arXiv:2503.04070",
        "units": {
            "positions": "Angstrom",
            "forces": "eV/Angstrom",
            "energy": "eV",
            "stress_raw": "raw VASP kbar, 6-vector Voigt (xx, yy, zz, yz, xz, xy)",
            "stress_ase": "eV/Angstrom^3, factor -0.1/160.2176634, Voigt order unchanged",
        },
        "stress_conversion_selftest": {
            "input_kbar": [-1000.0, -1000.0, -1000.0, 0.0, 0.0, 0.0],
            "output_ev_a3_first": conv_test,
        },
        "mode": "parquet" if args.parquet else "rows-api",
        "selection_rule": "file-order scan; tier1 chemsys O-Sr-Ti, tier2 O-Ti, tier3 Ti+O in chemsys; dedupe by matpes_id and geometry sha256 (species+positions 6dp)",
        "dropped_row_fields": "magmoms, bandgap, charges (bader/cm5/ddec6), cohesive/formation energies — not needed for ASE energy/forces/stress training",
        "splits": {},
    }

    import os

    os.makedirs(args.outdir, exist_ok=True)
    for split, quota, cap, fname in (
        ("train", args.train_n, args.max_scan_train, "train.xyz"),
        ("validation", args.valid_n, args.max_scan_valid, "validation.xyz"),
    ):
        t0 = time.time()
        if args.parquet:
            selected, tier_counts, scanned, total = scan_split_parquet(split, quota, cap, args.raw_dir, tier_order=tier_order)
        else:
            selected, tier_counts, scanned, total = scan_split(split, quota, cap, sleep_s=args.sleep, tier_order=tier_order)
        print(f"{split}: scanned={scanned}/{total} tiers={tier_counts} selected={len(selected)} "
              f"({time.time()-t0:.1f}s)", flush=True)
        if not selected:
            print(f"ERROR: no Ti-O rows found in {split} within scan cap {cap}", file=sys.stderr)
            prov["splits"][split] = {"error": "no Ti-O rows found", "scanned": scanned}
            continue
        with open(os.path.join(args.outdir, fname), "w") as fh:
            for _, row in selected:
                fh.write(row_to_extxyz(row, split))
        prov["splits"][split] = {
            "file": fname,
            "n_selected": len(selected),
            "rows_scanned": scanned,
            "num_rows_total": total,
            "tier_counts": {str(k): v for k, v in tier_counts.items()},
            "chemsys_set": sorted({r["chemsys"] for _, r in selected}),
            "selected": [
                {
                    "row_offset": off,
                    "matpes_id": r["matpes_id"],
                    "mp_id": r.get("mp_id"),
                    "formula_pretty": r.get("formula_pretty"),
                    "chemsys": r["chemsys"],
                    "nsites": r["nsites"],
                    "energy_eV": r["energy"],
                    "geom_sha256": geom_hash(r),
                }
                for off, r in selected
            ],
        }

    with open(os.path.join(args.outdir, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    print(f"wrote {args.outdir}/{{train,validation}}.xyz + provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
