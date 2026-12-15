#!/usr/bin/env python3
"""Loup-F Gate-1 screen driver: orchestration only (Python stdlib).

All compute is the native binaries in ./bin (loup_f_train / gate1a_ridge);
this script only assembles argv, runs fits sequentially, archives each fit's
stdout+stderr to a per-fit .log, hashes input data (SHA256), and reports
compact final-EMA validation rows (last epoch line; trainer evaluates EMA
weights) with explicit units. No test heads are ever passed. No timing
claims are made or parsed.

This driver targets the NEW native CLI being implemented in parallel
(the pre-existing binaries in ./bin are obsolete): loup_f_train parses
--init-head dst=src, and gate1a_ridge parses the literal flag set emitted
below (--epochs/--p-dim/--coll/--ema/--wE/--wF/--wS/--save-ckpt; no tail
args and no old checkpoint flags for the ridge).

Usage:
  python3 run_screen.py matrix --chemistry sto|water|... \
      --train TRAIN.xyz --valid VALID.xyz --out OUTDIR
  python3 run_screen.py hybrid --teacher-train T.xyz --teacher-valid T.xyz \
      --dft-train D.xyz --dft-valid D.xyz --out OUTDIR \
      [--seed 42] [--seed 43 ...] [--teacher-root DIR]

matrix: seed 42, S1 A/B/C (0/1/2) x P8/14/16, 12 epochs, batch 4, coll 0.
  Basis: warped-r (--basis-r2 0 --warp1 2 --warp2 2) for water and n3tbu,
  r^2 (--basis-r2 1 --warp1 0 --warp2 0) for every other chemistry.
  Single head name "teacher". Then one gate1a_ridge fit (literal new-CLI
  flags, S1-B, P16+coll) on the same pair; its per-probe final lines
  ([Ridge] S1/P8/P14/P16/P16+chi Va(...)) are recorded in the summary.
  For chemistry "sto" only, the S1-B/P14 fit also gets
  --check-gate0a-parity (single real final parity on valid frame 0).
  Three controls per chemistry follow (same schedule/seed/basis, no parity):
  S1-B P0 S1-only (--p-dim 0 --sw-mode 0 --coll 0), S1-B P14 --coll 1, and
  S1-B P14 --s1-regime 1 (pair-gated shared basis).
  Standalone n3tbu has no stress labels: --wS 0 on all its matrix fits
  (incl. ridge) and S recorded as null regardless of the printed token;
  mixtures (hybrid/shared pretrain) keep --wS 5.

hybrid: preset S1-B/P14 r^2 for every fit (--s1-regime {0,1}, hybrid only,
default 0, applies to ALL fits incl. shared; regime 1 appends -reg1 to the
output dir name). Per seed, the specialist fits:
  (1) teacher pretrain, 24 ep   (2) direct DFT, 24 ep
  (3) transfer DFT (init-trunk from (1) last EMA, --init-head dft=teacher), 24 ep
  (4) (3) + teacher replay --head-weight teacher=0.15, DFT-only validation, 24 ep
  (5) direct DFT with the same total optimizer steps as (1)+(4):
      epochs = ceil((24*ceil(Nt/4) + 24*ceil((Nt+Nd)/4)) / ceil(Nd/4))
  plus transfer_matched: same teacher parent as (3) but NO replay, DFT-only,
      epochs = ceil(24*ceil((Nt+Nd)/4) / ceil(Nd/4)), i.e. optimizer-step
      matched to the Stage-B replay fit (4).
  with Nt/Nd = actual train frame counts of the teacher/DFT files, batch 4.
  Optional --teacher-root DIR adds a DISTINCT shared arm (extra compute,
  explicitly NOT optimizer-step matched): one 24-ep shared pretrain over
  DIR/{sto,salt,hea,water,n3tbu,nanbocl4}/{train16,valid6}.xyz with repeated
  heads teacher=(sto,salt,hea), off24=(water,n3tbu), nb_r3=(nanbocl4), all
  r^2; then a 24-ep STO-only replay (dft=teacher transfer + 0.15 teacher
  replay on DIR/sto/train16.xyz, DFT-only validation) from the shared parent.
  The replay DFT pair is the hybrid --dft-train/--dft-valid pair (in the
  screen layout: dft/sto_qe/{train,valid}.xyz).
  With --teacher-root only, one more control direct_dft_shared_matched:
  direct DFT (no transfer) with optimizer steps matched to shared pretrain
  plus Stage-B replay, epochs =
  ceil(24*(ceil(Nshared/4) + ceil((Nt+Nd)/4)) / ceil(Nd/4)), where Nshared
  is the total train-frame count over all shared pretrain files (69 epochs
  for the STO screen inputs). Without --teacher-root the hybrid command is
  unchanged and works with any separate teacher/DFT file pair (separate
  output dirs for e.g. OOD MatPES vs matched-teacher MatPES runs).

The output directory must be fresh (absent or empty); stale results are
never reused. Exit code is nonzero on any fit failure, skipped dependent
fit, missing checkpoint, or unparsable final-epoch line. Run the complete
script under the owner's GPU guard; this script contains no guard code.
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Fixed recipe constants (identical across matrix/hybrid/shared/ridge).
# Geometry/H/switches match the loup_f_model.cuh defaults and the ridge
# defaults exactly, and are passed explicitly on every fit for parity:
# rc1=4.2 rc2=5.2 zbl=geometry(zbl) (screen/ridge fixed at default 1)
# H1=64 H-exp=16 sw-mode=2 (SW_ARITH) s1-regime=0.
# --------------------------------------------------------------------------
BATCH = 4
LR = "0.003"
LR_FINAL = "0.0001"
EMA = "0.95"
WEIGHTS = ("1", "20", "5")          # wE wF wS
# (--sw-mode/--s1-regime are added once by trainer_common so controls can
# override them without duplicating CLI args.)
def geometry(zbl=1):
    """Geometry/H flag block, spelled once; screen/ridge keep zbl=1."""
    return ["--zbl", str(zbl), "--rc1", "4.2", "--rc2", "5.2",
            "--H1", "64", "--H-exp", "16"]
WARPED_CHEMISTRIES = {"water", "n3tbu"}
MATRIX_SEED = 42
MATRIX_EPOCHS = 12
HYBRID_EPOCHS = 24
S1_LETTERS = "ABC"
# Shared-arm chemistry -> head name (teacher-root layout, see docstring).
SHARED_HEADS = (("sto", "teacher"), ("salt", "teacher"), ("hea", "teacher"),
                ("water", "off24"), ("n3tbu", "off24"),
                ("nanbocl4", "nb_r3"))
# New trainer epoch lines carry bare numbers (no per-token units):
#   [Epoch  12] loss=... | Tr(E=.. F=..) Va(E=%.2f F=%.2f S=%.3f)
# with Va(E=- F=- S=-) when no valid set exists. Units (from the
# trainer's [Epoch 0]/per-head lines) are meV/at, meV/A, meV/A^3.
EPOCH_RE = re.compile(
    r"\[Epoch\s+(\d+)\][^\n]*?Va\(E=([^\s)]+)\s+F=([^\s)]+)"
    r"(?:\s+S=([^\s)]+))?\)")
# New gate1a_ridge final per-probe lines, e.g.
#   [Ridge] S1 Va(E=0.01 F=0.02 S=0.03)   (units: meV/atom, meV/A, meV/A^3)
#   [Ridge] P16+chi Va(E=... F=... S=NA)  (S=NA -> stress missing, not zero)
RIDGE_RE = re.compile(
    r"\[Ridge\]\s+(\S+)\s+Va\(E=([0-9.eE+-]+)\s+F=([0-9.eE+-]+)"
    r"(?:\s+S=([^\s)]+))?\)")


def basis_flags(chemistry):
    if chemistry.lower() in WARPED_CHEMISTRIES:
        return ["--basis-r2", "0", "--warp1", "2", "--warp2", "2"]
    return ["--basis-r2", "1", "--warp1", "0", "--warp2", "0"]


def trainer_common(seed, epochs, s1_kind, p_dim, basis, *,
                   coll="0", sw_mode="2", s1_regime="0", wS="5"):
    return (["--s1-kind", str(s1_kind), "--p-dim", str(p_dim),
             "--coll", coll, "--sw-mode", sw_mode,
             "--s1-regime", s1_regime]
            + basis + geometry()
            + ["--tail-k", "0", "--tail-rc", "5.5",
               "--epochs", str(epochs), "--batch", str(BATCH),
               "--eval-every", str(epochs),
               "--lr", LR, "--lr-final", LR_FINAL, "--ema", EMA,
               "--wE", WEIGHTS[0], "--wF", WEIGHTS[1], "--wS", wS,
               "--seed", str(seed)])


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_extxyz_frames(path):
    """Streaming single-pass ExtXYZ frame count (valid files unchanged).

    Rejects nonpositive atom counts and truncated frames.
    """
    n_frames = 0
    with open(path) as f:
        while True:
            line = next(f, None)
            while line is not None and not line.strip():
                line = next(f, None)
            if line is None:
                break
            try:
                natoms = int(line.split()[0])
            except (ValueError, IndexError):
                raise ValueError(f"{path}: frame {n_frames + 1} does not "
                                 f"start with an atom count: {line!r}")
            if natoms <= 0:
                raise ValueError(f"{path}: frame {n_frames + 1} has "
                                 f"nonpositive atom count {natoms}")
            if next(f, None) is None:      # comment line
                raise ValueError(f"{path}: truncated ExtXYZ "
                                 f"frame {n_frames + 1}")
            for _ in range(natoms):        # atom lines
                if next(f, None) is None:
                    raise ValueError(f"{path}: truncated ExtXYZ "
                                     f"frame {n_frames + 1}")
            n_frames += 1
    if n_frames == 0:
        raise ValueError(f"{path}: no ExtXYZ frames found")
    return n_frames


def prepare_outdir(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output dir {out} exists and is not empty; "
                         "use a fresh directory (no stale result reuse)")
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_trainer_log(log_path, expected_epochs, s_is_null=False):
    """Final-EMA validation metrics from the LAST epoch line of the log.

    Tokens '-'/'NA' (or a missing S) parse to None. When s_is_null
    (standalone n3tbu: no stress labels), S is recorded as null
    regardless of what the trainer printed ('-', 'NA', or a zero).
    """
    hits = EPOCH_RE.findall(Path(log_path).read_text(errors="replace"))
    if not hits:
        return None
    ep, e_tok, f_tok, s_tok = hits[-1]
    if int(ep) != expected_epochs:
        return None
    try:
        e_val, f_val = float(e_tok), float(f_tok)
    except ValueError:
        return None
    if s_is_null:
        s_val = None
    else:
        try:
            s_val = float(s_tok)
        except (TypeError, ValueError):
            s_val = None
    return {"E_meV_per_atom": e_val, "F_meV_per_A": f_val,
            "S_meV_per_A3": s_val}


def parse_ridge_log(log_path, s_is_null=False):
    """Per-probe Va metrics from [Ridge] lines: {label: {E,F,S}}.

    Units are meV/atom, meV/A, meV/A^3. S is None (printed S=NA) when the
    stress term is unavailable (S=NA or absent) -- deliberately distinct
    from a genuine S=0.0. When s_is_null (standalone n3tbu), S is forced
    to None for every probe regardless of the printed token. Last
    occurrence per label wins.
    """
    probes = {}
    for label, e_rmse, f_rmse, s_rmse in RIDGE_RE.findall(
            Path(log_path).read_text(errors="replace")):
        if s_is_null:
            s_val = None
        else:
            try:
                s_val = float(s_rmse)
            except (TypeError, ValueError):
                s_val = None
        probes[label] = {"E_meV_per_atom": float(e_rmse),
                         "F_meV_per_A": float(f_rmse),
                         "S_meV_per_A3": s_val}
    return probes or None


def run_fit(row, argv, log_path, ckpt_path, kind, expected_epochs, dep_label,
            done, s_is_null=False):
    """Run one native fit; archive stdout+stderr; never reuse stale output."""
    row.update({"argv": argv, "log": str(log_path),
                "ckpt": str(ckpt_path) if ckpt_path else None})
    if dep_label is not None and done.get(dep_label) != "ok":
        row.update({"status": "skipped_dependency", "depends_on": dep_label})
        print(f"[skip] {row['label']} (depends on failed fit {dep_label!r})")
        done[row["label"]] = "skipped_dependency"
        return row
    print(f"[run ] {row['label']}")
    print("       " + shlex.join(argv))
    with open(log_path, "w") as log:
        log.write("# cmd: " + shlex.join(argv) + "\n")
        log.flush()
        rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
    row["returncode"] = rc
    if rc != 0:
        row["status"] = "failed"
    elif ckpt_path and not Path(ckpt_path).is_file():
        row.update({"status": "failed", "error": "checkpoint not produced"})
    elif kind == "trainer":
        parsed = parse_trainer_log(log_path, expected_epochs,
                                   s_is_null=s_is_null)
        if parsed is None:
            row.update({"status": "failed",
                        "error": "no parsable final-epoch metrics in log"})
        else:
            row.update({"status": "ok", "valid_final_ema": parsed})
    else:  # ridge: headline row is the final nested P16+chi probe
        probes = parse_ridge_log(log_path, s_is_null=s_is_null)
        headline = probes.get("P16+chi") if probes else None
        if headline is None:
            row.update({"status": "failed", "ridge_probes": probes,
                        "error": "no parsable [Ridge] P16+chi line in log"})
        else:
            row.update({"status": "ok", "valid_final_ema": headline,
                        "ridge_probes": probes})
    done[row["label"]] = row["status"]
    print(f"[{row['status']}] {row['label']} -> {log_path}")
    return row


def print_table(rows):
    print("\n%-34s %14s %14s %14s  %s" % ("fit", "E (meV/at)", "F (meV/A)",
                                        "S (meV/A^3)", "status"))
    for r in rows:
        m = r.get("valid_final_ema") or {}
        def fmt(key):
            if m.get(key) is not None:
                return f"{m[key]:.3f}"
            # Missing stress (S=NA) is distinct from a genuine 0.000.
            return "NA" if key == "S_meV_per_A3" and m else "-"
        print("%-34s %14s %14s %14s  %s" % (r["label"], fmt("E_meV_per_atom"),
              fmt("F_meV_per_A"), fmt("S_meV_per_A3"), r["status"]))


def write_summary(out, payload, rows):
    payload["fits"] = rows
    payload["ok"] = all(r["status"] == "ok" for r in rows)
    with open(Path(out) / "summary.json", "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print_table(rows)
    print(f"\nsummary: {Path(out) / 'summary.json'}")
    return 0 if payload["ok"] else 1


# --------------------------------------------------------------------------
# matrix subcommand
# --------------------------------------------------------------------------
def cmd_matrix(args, bins):
    train_bin, ridge_bin = bins
    out = prepare_outdir(args.out)
    inputs = {args.train: sha256_of(args.train),
              args.valid: sha256_of(args.valid)}
    basis = basis_flags(args.chemistry)
    # Standalone n3tbu has no stress labels: --wS 0 on every matrix fit
    # (incl. ridge) and S recorded as null. Mixtures (hybrid/shared) keep 5.
    s_null = args.chemistry.lower() == "n3tbu"
    wS_val = "0" if s_null else WEIGHTS[2]
    rows, done = [], {}
    for s1_kind in range(3):
        for p_dim in (8, 14, 16):
            label = f"matrix S1-{S1_LETTERS[s1_kind]} P{p_dim}"
            ckpt = out / f"s1{S1_LETTERS[s1_kind]}_p{p_dim}.loupf"
            argv = ([str(train_bin),
                     "--train-head", f"teacher={args.train}",
                     "--valid-head", f"teacher={args.valid}"]
                    + trainer_common(MATRIX_SEED, MATRIX_EPOCHS, s1_kind,
                                     p_dim, basis, wS=wS_val)
                    + ["--save-ckpt", str(ckpt)])
            if (args.chemistry.lower() == "sto" and s1_kind == 1
                    and p_dim == 14):
                argv.append("--check-gate0a-parity")
            rows.append(run_fit(
                {"label": label, "arm": "matrix", "chemistry": args.chemistry,
                 "seed": MATRIX_SEED, "epochs": MATRIX_EPOCHS,
                 "s1_kind": s1_kind, "p_dim": p_dim,
                 "wS": int(wS_val)}, argv,
                ckpt.with_suffix(".log"), ckpt, "trainer", MATRIX_EPOCHS,
                None, done, s_is_null=s_null))
    # Three compact controls per chemistry (same schedule/seed/basis):
    # S1-only (what Stage-2 buys), P14+coll (collective response value),
    # P14 regime-1 pair-gated shared basis (breadth/factorization cost).
    # No Gate0A parity on controls (parity stays on the original STO
    # S1-B/P14 grid fit only).
    controls = [
        ("s1b_p0_s1only", "S1-B P0 S1-only", 0,
         {"coll": "0", "sw_mode": "0", "s1_regime": "0"}),
        ("s1b_p14_coll", "S1-B P14 coll1", 14, {"coll": "1"}),
        ("s1b_p14_regime1", "S1-B P14 regime1", 14, {"s1_regime": "1"}),
    ]
    for stem, desc, p_dim, kw in controls:
        label = f"control {desc}"
        ckpt = out / f"{stem}.loupf"
        argv = ([str(train_bin),
                 "--train-head", f"teacher={args.train}",
                 "--valid-head", f"teacher={args.valid}"]
                + trainer_common(MATRIX_SEED, MATRIX_EPOCHS, 1, p_dim,
                                 basis, wS=wS_val, **kw)
                + ["--save-ckpt", str(ckpt)])
        rows.append(run_fit(
            {"label": label, "arm": "control", "chemistry": args.chemistry,
             "seed": MATRIX_SEED, "epochs": MATRIX_EPOCHS, "s1_kind": 1,
             "p_dim": p_dim, "wS": int(wS_val),
             "coll": int(kw.get("coll", "0")),
             "sw_mode": int(kw.get("sw_mode", "2")),
             "s1_regime": int(kw.get("s1_regime", "0"))}, argv,
            ckpt.with_suffix(".log"), ckpt, "trainer", MATRIX_EPOCHS,
            None, done, s_is_null=s_null))
    # One gate1a_ridge fit, literal new-CLI flags (no tail args, no old
    # checkpoint flags); geometry/H/switches identical to the trainer fits.
    rckpt = out / "ridge_p16.loupf"
    rargv = ([str(ridge_bin),
              "--train-head", f"teacher={args.train}",
              "--valid-head", f"teacher={args.valid}",
              "--epochs", str(MATRIX_EPOCHS), "--batch", str(BATCH),
              "--seed", str(MATRIX_SEED), "--s1-kind", "1",
              "--s1-regime", "0", "--p-dim", "16", "--coll", "1",
              "--sw-mode", "2"]
             + geometry() + basis
             + ["--lr", LR, "--lr-final", LR_FINAL, "--ema", EMA,
                "--wE", WEIGHTS[0], "--wF", WEIGHTS[1], "--wS", wS_val,
                "--save-ckpt", str(rckpt)])
    rows.append(run_fit(
        {"label": "ridge S1-B P16+coll probe", "arm": "ridge",
         "chemistry": args.chemistry, "seed": MATRIX_SEED,
         "epochs": MATRIX_EPOCHS, "s1_kind": 1, "p_dim": 16, "coll": 1,
         "wS": int(wS_val)},
        rargv, rckpt.with_suffix(".log"), rckpt, "ridge", None, None, done,
        s_is_null=s_null))
    return write_summary(out, {"subcommand": "matrix",
                               "chemistry": args.chemistry,
                               "basis": "warped-r" if basis[1] == "0" else "r2",
                               "wS": int(wS_val), "stress_is_null": s_null,
                               "inputs_sha256": inputs}, rows)


# --------------------------------------------------------------------------
# hybrid subcommand
# --------------------------------------------------------------------------
def cmd_hybrid(args, bins):
    train_bin, _ridge_bin = bins
    # Regime-1 groups are distinguished by output path suffix (e.g.
    # hybrid-sto -> hybrid-sto-reg1); regime 0 keeps the name unchanged.
    out_path = Path(args.out)
    if args.s1_regime == 1 and not out_path.name.endswith("-reg1"):
        out_path = out_path.with_name(out_path.name + "-reg1")
    out = prepare_outdir(out_path)
    seeds = args.seed or [42]
    try:
        n_teacher = count_extxyz_frames(args.teacher_train)
        n_dft = count_extxyz_frames(args.dft_train)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    steps_per_ep = lambda n: math.ceil(n / BATCH)
    total_steps_1_4 = (HYBRID_EPOCHS * steps_per_ep(n_teacher)
                       + HYBRID_EPOCHS * steps_per_ep(n_teacher + n_dft))
    epochs_matched = math.ceil(total_steps_1_4 / steps_per_ep(n_dft))
    # transfer_matched: optimizer steps of the Stage-B replay fit (4) alone.
    epochs_transfer_matched = math.ceil(
        HYBRID_EPOCHS * steps_per_ep(n_teacher + n_dft)
        / steps_per_ep(n_dft))
    n_shared = None
    epochs_shared_matched = None
    inputs = {p: sha256_of(p) for p in
              (args.teacher_train, args.teacher_valid,
               args.dft_train, args.dft_valid)}
    shared_files = []          # (chemistry, head, train_xyz, valid_xyz)
    if args.teacher_root:
        root = Path(args.teacher_root)
        for chem, head in SHARED_HEADS:
            tr, va = root / chem / "train16.xyz", root / chem / "valid6.xyz"
            shared_files.append((chem, head, tr, va))
        missing = [str(p) for _, _, tr, va in shared_files
                   for p in (tr, va) if not p.is_file()]
        if missing:
            print("error: --teacher-root is missing expected files:\n  "
                  + "\n  ".join(missing), file=sys.stderr)
            return 2
        for _, _, tr, va in shared_files:
            inputs[str(tr)] = sha256_of(tr)
            inputs[str(va)] = sha256_of(va)
        try:
            n_shared = sum(count_extxyz_frames(tr)
                           for _, _, tr, _ in shared_files)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        epochs_shared_matched = math.ceil(
            HYBRID_EPOCHS * (steps_per_ep(n_shared)
                             + steps_per_ep(n_teacher + n_dft))
            / steps_per_ep(n_dft))
    r2 = basis_flags("sto")    # hybrid preset is always r^2 (S1-B/P14)
    regime_tag = f"/reg{args.s1_regime}" if args.s1_regime else ""
    rows = []
    for seed in seeds:
        sdir = out / f"seed{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        done = {}
        tag = f"seed{seed}"

        def trainer_row(label, arm, epochs, heads, extra, dep):
            ckpt = sdir / f"{label}.loupf"
            argv = ([str(train_bin)] + heads
                    + trainer_common(seed, epochs, 1, 14, r2,
                                     s1_regime=str(args.s1_regime)) + extra
                    + ["--save-ckpt", str(ckpt)])
            return run_fit({"label": f"{tag} {label}", "arm": arm,
                            "seed": seed, "epochs": epochs, "s1_kind": 1,
                            "p_dim": 14, "s1_regime": args.s1_regime},
                           argv, ckpt.with_suffix(".log"),
                           ckpt, "trainer", epochs, dep, done)

        ht = ["--train-head", f"teacher={args.teacher_train}"]
        vt = ["--valid-head", f"teacher={args.teacher_valid}"]
        hd = ["--train-head", f"dft={args.dft_train}"]
        vd = ["--valid-head", f"dft={args.dft_valid}"]
        rows.append(trainer_row("pretrain_teacher", "specialist",
                                HYBRID_EPOCHS, ht + vt, [], None))          # (1)
        rows.append(trainer_row("direct_dft", "specialist",
                                HYBRID_EPOCHS, hd + vd, [], None))          # (2)
        xfer = ["--init-trunk", str(sdir / "pretrain_teacher.loupf"),
                "--init-head", "dft=teacher"]
        rows.append(trainer_row("transfer_dft", "specialist",
                                HYBRID_EPOCHS, hd + vd, xfer,
                                f"{tag} pretrain_teacher"))                 # (3)
        rows.append(trainer_row(
            "transfer_replay", "specialist", HYBRID_EPOCHS,
            hd + ht + vd,
            xfer + ["--head-weight", "teacher=0.15"],
            f"{tag} pretrain_teacher"))                                     # (4)
        rows.append(trainer_row("direct_dft_matched", "specialist",
                                epochs_matched, hd + vd, [], None))         # (5)
        rows.append(trainer_row("transfer_matched", "specialist",
                                epochs_transfer_matched, hd + vd, xfer,
                                f"{tag} pretrain_teacher"))                 # (6)
        if shared_files:
            str_heads, sva_heads = [], []
            for chem, head, tr, va in shared_files:
                str_heads += ["--train-head", f"{head}={tr}"]
                sva_heads += ["--valid-head", f"{head}={va}"]
            rows.append(trainer_row("shared_pretrain", "shared",
                                    HYBRID_EPOCHS, str_heads + sva_heads,
                                    [], None))
            sto_train16 = str(next(tr for c, _, tr, _ in shared_files
                                   if c == "sto"))
            rows.append(trainer_row(
                "shared_sto_replay", "shared", HYBRID_EPOCHS,
                hd + ["--train-head", f"teacher={sto_train16}"] + vd,
                ["--init-trunk", str(sdir / "shared_pretrain.loupf"),
                 "--init-head", "dft=teacher",
                 "--head-weight", "teacher=0.15"],
                f"{tag} shared_pretrain"))
            rows.append(trainer_row("direct_dft_shared_matched", "shared",
                                    epochs_shared_matched, hd + vd, [],
                                    None))
    payload = {"subcommand": "hybrid", "basis": "r2",
               "preset": f"S1-B/P14{regime_tag}",
               "s1_regime": args.s1_regime,
               "seeds": seeds, "inputs_sha256": inputs,
               "train_frames": {"teacher": n_teacher, "dft": n_dft,
                                **({"shared": n_shared}
                                   if n_shared is not None else {})},
               "matched_fit5": {"epochs": epochs_matched,
                                "steps_1_plus_4": total_steps_1_4},
               "transfer_matched_epochs": epochs_transfer_matched,
               "shared_matched": ({"epochs": epochs_shared_matched,
                                   "n_shared": n_shared}
                                  if epochs_shared_matched else None),
               "shared_arm": ("extra compute, not optimizer-step matched"
                              if shared_files else None)}
    return write_summary(out, payload, rows)


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="Loup-F Gate-1 screen driver (native binaries only).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_bins(p):
        p.add_argument("--bin", default=str(here / "bin" / "loup_f_train"),
                       help="loup_f_train binary (default: ./bin/loup_f_train)")
        p.add_argument("--ridge-bin",
                       default=str(here / "bin" / "gate1a_ridge"),
                       help="gate1a_ridge binary (default: ./bin/gate1a_ridge)")

    pm = sub.add_parser("matrix", help="S1 A/B/C x P8/14/16 + ridge screen")
    pm.add_argument("--chemistry", required=True,
                    help="e.g. sto, salt, hea, water, n3tbu, nanbocl4")
    pm.add_argument("--train", required=True, help="training ExtXYZ")
    pm.add_argument("--valid", required=True, help="validation ExtXYZ")
    pm.add_argument("--out", required=True, help="fresh output directory")
    add_bins(pm)
    pm.set_defaults(fn=cmd_matrix)

    ph = sub.add_parser("hybrid", help="teacher->DFT transfer comparison")
    ph.add_argument("--teacher-train", required=True)
    ph.add_argument("--teacher-valid", required=True)
    ph.add_argument("--dft-train", required=True,
                    help="DFT training ExtXYZ (screen layout: dft/sto_qe/train.xyz)")
    ph.add_argument("--dft-valid", required=True)
    ph.add_argument("--out", required=True, help="fresh output directory")
    ph.add_argument("--seed", type=int, action="append", default=None,
                    help="repeatable; default: 42")
    ph.add_argument("--teacher-root", default=None,
                    help="optional shared-teacher screen root containing "
                         "{sto,salt,hea,water,n3tbu,nanbocl4}/{train16,valid6}.xyz")
    ph.add_argument("--s1-regime", type=int, choices=(0, 1), default=0,
                    help="hybrid only: Stage-1 regime passed to ALL fits "
                         "(0=RegA default, 1=pair-gated). Regime 1 appends "
                         "-reg1 to the output directory name.")
    add_bins(ph)
    ph.set_defaults(fn=cmd_hybrid)

    args = ap.parse_args(argv)
    for flag, path in (("--bin", args.bin), ("--ridge-bin", args.ridge_bin)):
        if args.cmd == "hybrid" and flag == "--ridge-bin":
            continue                      # hybrid never calls the ridge binary
        if not Path(path).is_file():
            print(f"error: {flag} binary not found: {path} "
                  "(build with `make` in tools/loup_f_gate1 first)",
                  file=sys.stderr)
            return 2
    for f in ("train", "valid", "teacher_train", "teacher_valid",
              "dft_train", "dft_valid"):
        p = getattr(args, f, None)
        if p is not None and not Path(p).is_file():
            print(f"error: input file not found: {p}", file=sys.stderr)
            return 2
    for a, b in (("train", "valid"), ("teacher_train", "teacher_valid"),
                 ("dft_train", "dft_valid")):
        pa, pb = getattr(args, a, None), getattr(args, b, None)
        if pa is not None and pb is not None \
                and Path(pa).resolve() == Path(pb).resolve():
            print(f"error: train and validation paths must differ: {pa}",
                  file=sys.stderr)
            return 2
    try:
        return args.fn(args, (Path(args.bin), Path(args.ridge_bin)))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
