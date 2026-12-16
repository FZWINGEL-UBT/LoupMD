#!/usr/bin/env python3
"""Rebuild the 1,048,576-frame joint TRAIN split. Linux CPU, no network.

Usage: python prepare_million.py --cache-root CACHE --outdir FRESH

CACHE contains the relative paths in docs/loup_f/million_sources.json
(prefixes, development and seven evaluation panels), plus
loup-f-qualify/Prototype/train.parquet. Provide the unpacked TRAIN LMDBs
from docs/loup_f/million_shards.csv under CACHE/loup-f-balance/data/raw/
using the shard column as filenames. The member column gives the exact
mapping from the 241018 rattled-*-subsampled tarballs. Source URLs,
citations, units and SHA256 are in the same two manifests. Historical
prefixes and holdouts are required; this is not a fresh split from upstream.
Only training rows from the pinned raw files supply labels. All evaluation
files are used solely for exclusions. CSV indices are zero-based, except that
OMat24 keys are the literal decimal keys in the corresponding LMDB.

Reference stack: Linux, g++ (C++17), CPython 3.10.12 with fork, numpy 2.2.6,
ase 3.27.0, lmdb 3.0.0, orjson 3.13.0 and pyarrow 25.0.1. Uses up to 19 workers.
Different BLAS builds can change wrapping at cell boundaries; compare the two
released digests before treating a regenerated dataset as byte-identical.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().with_name("million_data")
PINNED = {
    "matpes": "a3d5b8ee443761b4004ffbca1559e57ea3e600fce49e7837dd5e11f66aa2d12e",
    "omat24": "b688572b4aa45b114892dfe53fd6b61d7525cc50ca61d3c8c9f67ee5cb65d2a3",
}


def require_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while block := src.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")


MANIFESTS = RECIPE.parents[2] / "docs/loup_f"
SOURCE_SHA256 = "8ae2d4cf96f0e6c6a1e150c2b58ba9df9ccfc0dc907319b0212fb7eb6bbf34ea"


def load(name, digest):
    with (MANIFESTS / name).open(encoding="utf-8") as f:
        text = f.read()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"Changed manifest: {name}")
    return text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Replay requires assertion checks enabled")
    cache = args.cache_root.resolve(strict=True)
    out = args.outdir.resolve()
    if out.is_relative_to(RECIPE.parents[2]):
        parser.error("Choose a fresh output directory outside the repository")
    sources = json.loads(load("million_sources.json", SOURCE_SHA256))
    omat = sources["omat24"]
    members = {}
    for r in csv.DictReader(load(omat["member_index"], omat["index_sha256"]).splitlines()):
        for k in ("sampling_K", "ordinal", "bytes", "rows"):
            r[k] = int(r[k])
        r["calc_id"] = r["member"].split("/")[0]
        members[r.pop("shard")] = r
    for name, digest in sources["inputs"].items():
        require_hash(cache / name, digest)
    require_hash(cache / "loup-f-qualify/Prototype/train.parquet", sources["matpes"]["sha256"])
    raw = cache / "loup-f-balance/data/raw"
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    tmp = out / "tmp"
    tmp.mkdir()
    for name, rows in [("members", members), ("inputs", sources["inputs"]), ("sources", sources)]:
        (out / (name + ".json")).write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")
    env = dict(
        os.environ,
        LOUPF_DATA_ROOT=str(cache),
        LOUPF_TRAIN_LMDB=str(raw),
        TMPDIR=str(tmp),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            RECIPE / "geometry.cpp",
            "-o",
            tmp / "geometry.so",
        ],
        cwd=out,
        env=env,
        check=True,
    )
    for stage in ("boundary", "census", "draw", "prepare", "assemble", "certify"):
        subprocess.run([sys.executable, "-u", RECIPE / f"{stage}.py"], cwd=out, env=env, check=True)
    audit = json.loads((out / "audit.json").read_text())
    for head, expected in PINNED.items():
        if audit[head]["xyz_sha256"] != expected:
            raise ValueError(
                f"{head} passes split checks but differs from the original release; check BLAS and versions"
            )
    print("Both pinned TRAIN XYZ digests match.")


if __name__ == "__main__":
    main()
