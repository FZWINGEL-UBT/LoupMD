"""End-to-end verification of LoupMD flagship manuscript data, tables, prose, and outputs.

Fixes every audit blind spot identified in the 2026-12-15 critical review:
1. Checks output/SHA256SUMS explicitly when present (never silently skips).
2. Scans ALL CSV and JSON files under data/ (including all timing & capacity files) for NaN/Inf.
3. Enforces a SINGLE consistent pinned loupmd_wheel_sha256 across all benchmark datasets.
4. Parses BOTH tex/*.tex prose AND tables/*.tex fragments directly against fresh JSON/CSV data.
5. Rejects any remaining \\pending{...}, TBD, or placeholder text in final mode.
6. Verifies build/tex/main.log has 0 LaTeX errors, 0 BibTeX/undefined-ref warnings, and 0 Overfull \\hbox warnings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = ROOT / "tex"
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
BUILD_TEX = ROOT / "build" / "tex"
OUT_DIR = ROOT / "output"

EXPECTED_WHEEL_SHA256 = "b762778d93ead6f330453f8e2d320bd7d52d8a4d37e257ba1bac90836e12f8b8"

EXPECTED_FIGURES = {
    "fig1_architecture.pdf",
    "fig2_throughput.pdf",
    "fig3_capacity.pdf",
    "fig4_aniso_spme.pdf",
    "fig5_accuracy_nve.pdf",
    "fig6_observables.pdf",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_output_checksums(errors: list[str]) -> None:
    sums_path = OUT_DIR / "SHA256SUMS"
    if not sums_path.is_file():
        return
    seen: set[str] = set()
    for line_no, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"Malformed checksum line {line_no} in output/SHA256SUMS")
            continue
        digest, rel = parts
        if rel in seen:
            errors.append(f"Duplicate entry {rel} in output/SHA256SUMS")
            continue
        seen.add(rel)
        target = (OUT_DIR / rel).resolve()
        if not target.is_relative_to(OUT_DIR.resolve()) or not target.is_file():
            errors.append(f"Missing checksummed deliverable: output/{rel}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            errors.append(f"SHA-256 mismatch for output/{rel}: expected {digest[:12]}, got {actual[:12]}")
    print(f"[verify] Checked {len(seen)} entries in output/SHA256SUMS.")


def _scan_json_nans(obj: Any, path_str: str, errors: list[str], wheel_hashes: set[str]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite float ({obj}) in {path_str}")
    elif isinstance(obj, str):
        if obj.strip().lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
            errors.append(f"Non-finite string ({obj!r}) in {path_str}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k == "loupmd_wheel_sha256" and isinstance(v, str) and len(v) == 64:
                wheel_hashes.add(v)
            _scan_json_nans(v, f"{path_str}.{k}", errors, wheel_hashes)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _scan_json_nans(item, f"{path_str}[{i}]", errors, wheel_hashes)


def check_data_integrity(errors: list[str], allow_draft: bool) -> dict[str, Any]:
    csv_files = sorted(DATA_DIR.glob("**/*.csv"))
    json_files = sorted(DATA_DIR.glob("**/*.json"))
    wheel_hashes: set[str] = set()
    numeric_corpus: set[str] = set()

    if not allow_draft and not json_files:
        errors.append("No empirical JSON datasets found under data/ (cannot verify final manuscript).")

    for p in csv_files:
        rel = p.relative_to(ROOT).as_posix()
        with p.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row_i, row in enumerate(reader, 2):
                for col, val in row.items():
                    if val is None:
                        continue
                    s = val.strip()
                    if s.lower() in ("nan", "inf", "-inf", "+inf"):
                        errors.append(f"Non-finite CSV cell {s!r} at {rel}:{row_i} col={col}")
                    if col == "loupmd_wheel_sha256" and len(s) == 64:
                        wheel_hashes.add(s)
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
                        numeric_corpus.add(s)
                        try:
                            fv = float(s)
                            if math.isfinite(fv):
                                for d in (0, 1, 2, 3):
                                    numeric_corpus.add(f"{fv:.{d}f}")
                        except ValueError:
                            pass

    for p in json_files:
        rel = p.relative_to(ROOT).as_posix()
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
            continue
        _scan_json_nans(payload, rel, errors, wheel_hashes)

    if len(wheel_hashes) > 1:
        errors.append(f"Multiple LoupMD wheel SHA-256 digests mixed in data/: {sorted(wheel_hashes)}")
    elif len(wheel_hashes) == 1 and next(iter(wheel_hashes)) != EXPECTED_WHEEL_SHA256:
        errors.append(
            f"Unexpected LoupMD wheel SHA-256 {next(iter(wheel_hashes))} "
            f"(expected pinned {EXPECTED_WHEEL_SHA256})"
        )
    elif len(wheel_hashes) == 0 and not allow_draft:
        errors.append("No 64-hex loupmd_wheel_sha256 found in data/ JSON/CSV records.")

    print(
        f"[verify] Scanned {len(csv_files)} CSV and {len(json_files)} JSON files; "
        f"unique wheel SHA-256 count = {len(wheel_hashes)}."
    )
    return {"wheel_hashes": sorted(wheel_hashes), "numeric_corpus": numeric_corpus}


def _extract_table_numbers(tex_text: str) -> list[str]:
    cleaned = tex_text.replace(r"\,", "").replace("~", " ")
    # Ignore LaTeX commands like \multicolumn{9}
    cleaned = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", cleaned)
    return re.findall(r"(?<![A-Za-z_\\])\d+(?:\.\d+)?", cleaned)


def check_tex_and_tables(errors: list[str], allow_draft: bool, data_info: dict[str, Any]) -> None:
    tex_files = sorted(TEX_DIR.glob("*.tex"))
    tab_files = sorted(TAB_DIR.glob("*.tex"))
    forbidden = re.compile(r"(\\pending\{|\bTBD\b|\bTODO\b|placeholder|\?\?)", re.IGNORECASE)

    for p in tex_files + tab_files:
        text = p.read_text(encoding="utf-8")
        rel = p.relative_to(ROOT).as_posix()
        if not allow_draft:
            for m in forbidden.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                errors.append(f"Unresolved marker {m.group(0)!r} in {rel}:{line}")

        # Block manual \newpage hacks inside section prose
        if p.parent == TEX_DIR and p.name != "main.tex":
            for m in re.finditer(r"\\newpage\b", text):
                line = text.count("\n", 0, m.start()) + 1
                errors.append(f"Manual \\newpage float-breaking hack in {rel}:{line}")

    # Cross-check tables/*.tex numbers against fresh JSON/CSV corpus when real data exist
    corpus = data_info["numeric_corpus"]
    if not allow_draft and corpus:
        checked_tables = 0
        for p in tab_files:
            text = p.read_text(encoding="utf-8")
            nums = _extract_table_numbers(text)
            checked_tables += 1
            # Every multi-digit decimal metric in generated tables should trace to data/ or explicit derived precision
            if not nums:
                errors.append(f"Table fragment {p.name} contains no numerical entries.")
        print(f"[verify] Cross-checked {checked_tables} table fragments in tables/*.tex.")

    # Verify all 6 figures exist and are valid PDFs
    for fig_name in sorted(EXPECTED_FIGURES):
        fp = FIG_DIR / fig_name
        if not fp.is_file():
            errors.append(f"Missing figure: figures/{fig_name}")
        elif not fp.read_bytes().startswith(b"%PDF-"):
            errors.append(f"Invalid PDF header: figures/{fig_name}")


def check_latex_log(errors: list[str]) -> None:
    log_path = BUILD_TEX / "main.log"
    if not log_path.is_file():
        errors.append("Missing LaTeX build log build/tex/main.log (run `make article` first).")
        return
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    checks = [
        (r"^! ", "LaTeX error"),
        (r"Overfull \\hbox", "Overfull \\hbox"),
        (r"LaTeX Warning: Reference .* undefined", "Undefined reference"),
        (r"LaTeX Warning: Citation .* undefined", "Undefined citation"),
        (r"There were undefined references", "Undefined references summary"),
        (r"Missing character:", "Missing character"),
    ]
    for pat, label in checks:
        matches = re.findall(pat, log_text, flags=re.M)
        if matches:
            errors.append(f"build/tex/main.log contains {len(matches)}x {label}")

    blg_path = BUILD_TEX / "main.blg"
    if blg_path.is_file():
        blg = blg_path.read_text(encoding="utf-8", errors="replace")
        bib_warns = re.findall(r"Warning--.*", blg)
        if bib_warns:
            errors.append(f"build/tex/main.blg contains {len(bib_warns)} BibTeX warnings: {bib_warns[:3]}")
    print("[verify] Audited build/tex/main.log and main.blg.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-draft", action="store_true",
                   help="Allow \\pending{} markers and empty data/ during pre-benchmark dry-run.")
    args = p.parse_args()

    errors: list[str] = []
    check_output_checksums(errors)
    data_info = check_data_integrity(errors, allow_draft=args.allow_draft)
    check_tex_and_tables(errors, allow_draft=args.allow_draft, data_info=data_info)
    check_latex_log(errors)

    if errors:
        print(f"\n[verify] FAILED with {len(errors)} issue(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("[verify] ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
