#!/usr/bin/env python3
"""Extract per-(model, species) JSON files for newest wcwitt/symmetrix (f82a0952).

Works purely on CPU (CUDA_VISIBLE_DEVICES="") without needing the compiled symmetrix
C++ extension — imports symmetrix.extract_mace_data directly from the checked-out
wcwitt/symmetrix source tree using a clean torch+mace-torch+graph-longrange venv
(without cuequivariance, per Benchmark_loup install.sh).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
import types
from importlib.metadata import version
from pathlib import Path

DEFAULT_JOBS = [
    ("omat0-medium", "mace-omat-0-medium.model", None, ["O", "Sr", "Ti"]),
    ("omat0-medium", "mace-omat-0-medium.model", None, ["Cl", "Na"]),
    ("omat0-small", "mace-omat-0-small.model", "omat_pbe", ["O", "Sr", "Ti"]),
    ("mh1-omat", "mace-mh-1.model", "omat_pbe", ["O", "Sr", "Ti"]),
    ("off24-medium", "MACE-OFF24_medium.model", None, ["H", "O"]),
    ("polar1-s", "MACE-POLAR-1-S.model", None, ["H", "O"]),
    ("polar1-m", "MACE-POLAR-1-M.model", None, ["H", "O"]),
    ("polar1-l", "MACE-POLAR-1-L.model", None, ["H", "O"]),
    ("omol0-xl", "MACE-omol-0-extra-large-1024.model", "omol", ["H", "O"]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract wcwitt/symmetrix per-(model, species) JSONs.")
    ap.add_argument("--symmetrix-src", type=Path, required=True,
                    help="Root of checked-out wcwitt/symmetrix repo")
    ap.add_argument("--models-dir", type=Path, required=True,
                    help="Directory containing MACE .model checkpoints")
    ap.add_argument("--outdir", type=Path, required=True,
                    help="Output directory for .sym.json files")
    ap.add_argument("--commit", default="f82a095252e4a43e789e4a486f6f560ce5a2f4ba")
    ap.add_argument("--num-spline-points", type=int, default=1024)
    ap.add_argument("--r-min", type=float, default=0.5)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sym_pkg_dir = args.symmetrix_src / "symmetrix" / "source" / "symmetrix"
    if not (sym_pkg_dir / "extract_mace_data.py").is_file():
        raise FileNotFoundError(f"extract_mace_data.py not found under {sym_pkg_dir}")

    # Load symmetrix.extract_mace_data without importing compiled C++ _sym extension
    pkg = types.ModuleType("symmetrix")
    pkg.__path__ = [str(sym_pkg_dir)]
    sys.modules["symmetrix"] = pkg
    from symmetrix.extract_mace_data import extract_mace_data  # type: ignore

    sym_ver = (args.symmetrix_src / "VERSION").read_text().strip()
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = []

    for key, fname, head, species in DEFAULT_JOBS:
        sp_sorted = sorted(species)
        tag = "-".join(sp_sorted)
        out_path = args.outdir / f"{key}-{tag}.sym.json"
        if not args.force and out_path.is_file() and out_path.stat().st_size > 1024:
            print(f"[skip] {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
            summary.append({"key": key, "species": sp_sorted, "file": out_path.name,
                            "sha256": sha256_file(out_path), "status": "ok"})
            continue

        ckpt = args.models_dir / fname
        if not ckpt.is_file():
            print(f"[missing] {ckpt}", flush=True)
            summary.append({"key": key, "species": sp_sorted, "status": "missing_ckpt"})
            continue

        print(f"[extract] {key} {sp_sorted} (head={head}) ...", flush=True)
        try:
            data = extract_mace_data(
                str(ckpt),
                sp_sorted,
                head,
                num_spline_points=args.num_spline_points,
                r_min=args.r_min,
            )
            data["extracted_with"] = {
                "symmetrix": f"{sym_ver}+{args.commit[:8]}",
                "mace-torch": version("mace-torch"),
                "torch": version("torch"),
            }
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(out_path)
            digest = sha256_file(out_path)
            print(f"[ok] {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB) sha256={digest[:12]}", flush=True)
            summary.append({"key": key, "species": sp_sorted, "file": out_path.name,
                            "sha256": digest, "size_mb": round(out_path.stat().st_size / 1e6, 2), "status": "ok"})
        except Exception as exc:
            print(f"[unsupported/fail] {key} {sp_sorted}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            summary.append({"key": key, "species": sp_sorted, "status": "error", "error": f"{type(exc).__name__}: {exc}"})

    (args.outdir / "extract_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    sha_lines = [f"{r['sha256']}  {r['file']}" for r in summary if r.get("status") == "ok"]
    (args.outdir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")
    print(f"[done] Extracted {len(sha_lines)}/{len(DEFAULT_JOBS)} models -> {args.outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
