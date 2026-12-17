#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Public-only Alexandria benchmark-guard metadata recovery (residual IDs).

Alexandria, CC BY 4.0: Cavignac et al., https://doi.org/10.1088/2515-7639/ae6620.
OPTIMADE endpoint: https://alexandria.icams.rub.de/pbe/v1/structures (v1.1.0).

Recovers chemical_formula_reduced for PUBLIC benchmarks_pbe IDs absent from
the PUBLIC pressure/WBM veto union, via bounded OPTIMADE filter queries with
EXACTLY the fields id, immutable_id, chemical_formula_reduced. No other
fields, credentials, labels, structures, or non-public identifiers.

Governing constraints (Main approval): batches of at most 200 IDs,
sequential, at most 124 new calls, >=1 s between call starts, NO retries,
stop immediately on any throttling/server error. Resumable via retained
per-batch response files. Strict per-batch response equality is checked;
explicit missing IDs are listed in the receipt. Ambiguity (duplicate or
conflicting returns, unrequested IDs, unparseable formulas) fails closed:
no supplement is emitted. The supplement (covered rows only, sorted by
parent) uses the G canonical reduced-formula convention: elements sorted
by symbol with explicit counts (including 1), e.g. Ac1Ge1Pt1.

Inputs are pinned by SHA-256 inside the receipt. The supplement CSV is a
private artifact under the operator home (never committed); only the
metadata-only receipt (digests + counts) is retained in-tree.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://alexandria.icams.rub.de/pbe/v1/structures"
FIELDS = "id,immutable_id,chemical_formula_reduced"
BATCH = 200
MIN_INTERVAL_S = 1.05
TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(path, col):
    ids = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            v = (row.get(col) or "").strip()
            if v:
                ids.add(v)
    return ids


def canonical_formula(raw):
    """G canonical form: symbol-sorted elements with explicit counts."""
    if raw is None:
        raise ValueError("missing formula")
    text = re.sub(r"\s+", "", str(raw))
    if not text:
        raise ValueError("empty formula")
    counts = {}
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() != pos:
            raise ValueError(f"unparseable formula: {raw!r}")
        pos = m.end()
        counts[m.group(1)] = counts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
    if pos != len(text) or not counts:
        raise ValueError(f"unparseable formula: {raw!r}")
    return "".join(f"{el}{counts[el]}" for el in sorted(counts))


def fetch(filter_expr, page_limit):
    params = {"filter": filter_expr, "response_fields": FIELDS, "page_limit": str(page_limit)}
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, headers={"User-Agent": "loup-f3r-scale-public/1 (public benchmark IDs only)"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read(), round(time.time() - t0, 3), None
    except urllib.error.HTTPError as e:
        body = e.read()[:300].decode("utf-8", "replace") if hasattr(e, "read") else ""
        return e.code, None, round(time.time() - t0, 3), body
    except Exception as e:  # noqa: BLE001 - receipt diagnostics
        return None, None, round(time.time() - t0, 3), f"{type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", required=True, help="public benchmarks ids.csv (# mat_id column)")
    p.add_argument("--veto", required=True, help="public pressure/WBM veto.csv (parent column)")
    p.add_argument("--workdir", required=True, help="private operator dir holding pull_<n>.json batch files")
    p.add_argument("--supplement", required=True, help="private output CSV parent,reduced_formula")
    p.add_argument("--receipt", required=True, help="metadata-only receipt JSON (digests + counts)")
    p.add_argument("--batch", type=int, default=BATCH)
    args = p.parse_args()
    if args.batch > 200:
        p.error("batch size must be <= 200 (Main approval constraint)")
    os.makedirs(args.workdir, exist_ok=True)

    bench_sha = sha256_file(args.bench)
    veto_sha = sha256_file(args.veto)
    bench = read_ids(args.bench, "# mat_id")
    veto = read_ids(args.veto, "parent")
    residual = sorted(bench - veto)
    batches = [residual[i:i + args.batch] for i in range(0, len(residual), args.batch)]

    receipt = {
        "tool": "tools/loup_f3r_data/scale_public.py",
        "source": "Alexandria CC BY 4.0 (Cavignac et al., doi:10.1088/2515-7639/ae6620)",
        "api": API, "fields": FIELDS.split(","),
        "constraints": {"batch_max": 200, "call_max": 124, "min_interval_s": MIN_INTERVAL_S, "retries": 0},
        "inputs": {
            "bench": {"path": args.bench, "sha256": bench_sha, "distinct_ids": len(bench)},
            "veto": {"path": args.veto, "sha256": veto_sha, "distinct_parents": len(veto)},
        },
        "residual_count": len(residual),
        "batches_total": len(batches),
        "resumed_batches": 0, "new_calls": 0,
        "batch_summaries": [], "errors": [],
        "missing_ids": [], "extra_ids": [], "duplicate_ids": [],
        "conflicts": [], "unparseable": [],
        "complete": False, "ambiguity": False,
        "supplement": None,
    }

    seen = {}          # id -> (immutable_id, raw formula)
    last_start = None
    stopped = False
    for idx, ids in enumerate(batches):
        path = os.path.join(args.workdir, f"pull_{idx:03d}.json")
        resumed = False
        if os.path.exists(path):
            try:
                doc = json.load(open(path))
                resumed = True
            except Exception:
                doc = None
        elapsed = None
        if resumed:
            receipt["resumed_batches"] += 1
        else:
            if last_start is not None:
                wait = MIN_INTERVAL_S - (time.time() - last_start)
                if wait > 0:
                    time.sleep(wait)
            last_start = time.time()
            expr = " OR ".join(f'id="{i}"' for i in ids)
            status, body, elapsed, err = fetch(expr, len(ids))
            receipt["new_calls"] += 1
            if status != 200 or body is None:
                receipt["errors"].append({"batch": idx, "status": status, "error": err})
                receipt["batch_summaries"].append(
                    {"batch": idx, "ids": len(ids), "count": None, "elapsed_s": elapsed, "resumed": False})
                stopped = True
                break
            doc = json.loads(body)
            with open(path, "wb") as fh:
                fh.write(body)
        # Strict response equality + ambiguity detection for this batch.
        requested = set(ids)
        returned = []
        for item in doc.get("data") or []:
            attrs = item.get("attributes") or {}
            rid = item.get("id")
            returned.append(rid)
            if rid not in requested:
                receipt["extra_ids"].append(rid)
                receipt["ambiguity"] = True
            if rid in seen:
                if seen[rid] != (attrs.get("immutable_id"), attrs.get("chemical_formula_reduced")):
                    receipt["conflicts"].append(rid)
                receipt["duplicate_ids"].append(rid)
                receipt["ambiguity"] = True
            else:
                seen[rid] = (attrs.get("immutable_id"), attrs.get("chemical_formula_reduced"))
        if len(returned) != len(set(returned)):
            receipt["ambiguity"] = True
        receipt["batch_summaries"].append(
            {"batch": idx, "ids": len(ids), "count": len(returned), "elapsed_s": elapsed, "resumed": resumed})

    receipt["missing_ids"] = sorted(set(residual) - set(seen))
    receipt["complete"] = not stopped and not receipt["missing_ids"] and not receipt["ambiguity"]

    if not receipt["ambiguity"]:
        # Canonicalize (G convention); parse failures are ambiguity -> fail closed.
        rows = []
        for rid in sorted(seen):
            immutable_id, raw = seen[rid]
            try:
                rows.append({"parent": rid, "reduced_formula": canonical_formula(raw),
                             "_immutable_id": immutable_id, "_raw": raw})
            except ValueError:
                receipt["unparseable"].append({"id": rid, "raw": raw})
                receipt["ambiguity"] = True
        if not receipt["ambiguity"]:
            with open(args.supplement, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["parent", "reduced_formula"])
                w.writeheader()
                for r in rows:
                    w.writerow({"parent": r["parent"], "reduced_formula": r["reduced_formula"]})
            receipt["supplement"] = {
                "path": args.supplement, "rows": len(rows),
                "sha256": sha256_file(args.supplement),
                "columns": ["parent", "reduced_formula"],
                "formula_convention": "G canonical: symbol-sorted element+explicit count (incl. 1)",
            }
            receipt["complete"] = not stopped and not receipt["missing_ids"]

    with open(args.receipt, "w") as fh:
        json.dump(receipt, fh, indent=1, sort_keys=True)
    print(json.dumps({
        "residual_count": receipt["residual_count"], "batches_total": receipt["batches_total"],
        "resumed_batches": receipt["resumed_batches"], "new_calls": receipt["new_calls"],
        "errors": receipt["errors"], "missing_count": len(receipt["missing_ids"]),
        "missing_first20": receipt["missing_ids"][:20],
        "extra_count": len(receipt["extra_ids"]), "duplicate_count": len(receipt["duplicate_ids"]),
        "conflicts": receipt["conflicts"][:20], "unparseable_count": len(receipt["unparseable"]),
        "complete": receipt["complete"], "ambiguity": receipt["ambiguity"],
        "supplement": receipt["supplement"],
        "receipt": args.receipt, "receipt_sha256": sha256_file(args.receipt),
    }, indent=1), flush=True)
    return 0 if receipt["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
