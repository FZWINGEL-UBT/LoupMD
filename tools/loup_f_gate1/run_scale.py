#!/usr/bin/env python3
"""Loup-F Gate-1 scale driver: ONE native fit per invocation (stdlib only).

The operator schedules paired runs identically (same seed/data, only
--regime differs). All compute is bin/loup_f_train (blocked SOAP, native
defaults); this script only builds argv, archives stdout+stderr to fit.log,
parses the trainer's stable epoch lines, and writes summary.json with
frame counts, input SHA256s (hashed once, before launch), the exact
command, and final vs best validation metrics kept clearly distinct.
No test heads, no timing. A finite trained result that is worse than
epoch 0 is VALID: it is recorded with improved=false, not rejected.

Preset (same geometry/config as the hybrid screen, S1-B/P14): sw-mode 2,
coll 0, zbl <mode> (default 1; 2 = C^2 shifted ZBL V4), basis r^2 warp 0/0,
rc 4.2/5.2, tail 0/5.5, H1 64, H-exp 16,
EMA 0.98, lr 0.003 -> 0.0001, wE/wF/wS 1/20/5. --save-ckpt keeps the final
checkpoint and --save-best the best-valid one (over evaluated epochs,
including the last), as separate files.

Usage:
  python3 run_scale.py --train TRAIN.xyz --valid VALID.xyz --head dft \
      --out OUTDIR [--seed N] [--epochs 24] [--batch 32] \
      [--eval-every 4] [--regime 0|1] [--zbl 0|1|2] \
      [--init-trunk CKPT --init-head HEAD=SRC_HEAD] [--bin PATH]
Warm start is a matched pair: --init-trunk CKPT plus --init-head whose
DST must equal --head (trainer clones SRC_HEAD weights into the new head).
No replay, no --head-weight.
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from run_screen import (geometry, LR, LR_FINAL, WEIGHTS, basis_flags,
                        count_extxyz_frames, prepare_outdir, sha256_of)

EPOCH_RE = re.compile(
    r"\[Epoch\s+(\d+)\]\s+loss=([^\s|]+)\s*\|[^\n]*?"
    r"Va\(E=([^\s)]+)\s+F=([^\s)]+)(?:\s+S=([^\s)]+))?\)(\s+\*BEST\*)?")
EPOCH0_RE = re.compile(
    r"\[Epoch\s+0\]\s+Valid E=([^\s]+)(?:\s+meV/at)?\s+F=([^\s]+)")


def num(token):
    try:
        val = float(token)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def parse_log(text):
    """(epoch0_F, final_metrics, best_metrics) from stable trainer lines."""
    m0 = EPOCH0_RE.search(text)
    epoch0_f = num(m0.group(2)) if m0 else None
    hits = []
    for ep, loss, e_tok, f_tok, s_tok, best_tag in EPOCH_RE.findall(text):
        hits.append((int(ep), {
            "epoch": int(ep), "loss": num(loss),
            "E_meV_per_atom": num(e_tok), "F_meV_per_A": num(f_tok),
            "S_meV_per_A3": num(s_tok)}, bool(best_tag)))
    final = hits[-1][1] if hits else None
    best = None
    for _ep, metrics, is_best in hits:
        if is_best:
            best = metrics
    return epoch0_f, final, best


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, help="training ExtXYZ")
    ap.add_argument("--valid", required=True, help="validation ExtXYZ")
    ap.add_argument("--head", required=True,
                    help="explicit DFT head name for train+valid, e.g. dft")
    ap.add_argument("--out", required=True, help="fresh output directory")
    ap.add_argument("--seed", type=int, default=42,
                    help="any valid uint64 seed (default 42)")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=4,
                    help="evaluate (and track best) every N epochs and at "
                         "the last epoch")
    ap.add_argument("--regime", type=int, choices=(0, 1), default=0,
                    help="--s1-regime: 0=RegA, 1=pair-gated shared basis")
    ap.add_argument("--zbl", type=int, choices=(0, 1, 2), default=1,
                    help="native --zbl mode: 0/1 unchanged, "
                         "2 = C^2 shifted ZBL V4 (default 1)")
    ap.add_argument("--init-trunk", default=None,
                    help="warm-start checkpoint (requires --init-head)")
    ap.add_argument("--init-head", default=None,
                    help="DST=SRC with DST == --head (requires --init-trunk)")
    ap.add_argument("--bin", default=str(here / "bin" / "loup_f_train"))
    args = ap.parse_args(argv)

    def err(msg):
        print(f"error: {msg}", file=sys.stderr)

    if not args.head or "=" in args.head or any(c.isspace() for c in args.head):
        err(f"invalid --head name: {args.head!r}")
        return 2
    if args.epochs < 1 or args.batch < 1 or args.eval_every < 1:
        err("--epochs, --batch and --eval-every must be >= 1")
        return 2
    if not 0 <= args.seed <= 2 ** 64 - 1:
        err(f"--seed out of uint64 range: {args.seed}")
        return 2
    if (args.init_trunk is None) != (args.init_head is None):
        err("--init-trunk and --init-head must be given together")
        return 2
    if args.init_head is not None:
        parts = args.init_head.split("=")
        if len(parts) != 2 or parts[0] != args.head or not parts[1]:
            err(f"--init-head must be {args.head}=SRC_HEAD, got "
                f"{args.init_head!r}")
            return 2
    for label, p in (("--bin", args.bin), ("--train", args.train),
                     ("--valid", args.valid), ("--init-trunk", args.init_trunk)):
        if p is not None and not Path(p).is_file():
            err(f"{label} file not found: {p}")
            return 2
    # Hash every input exactly once, before launch; train != valid by
    # identity (samefile/hardlink) and by content (equal SHA256).
    inputs_sha256 = {str(args.train): sha256_of(args.train),
                     str(args.valid): sha256_of(args.valid)}
    if args.init_trunk is not None:
        inputs_sha256[str(args.init_trunk)] = sha256_of(args.init_trunk)
    if os.path.samefile(args.train, args.valid) \
            or inputs_sha256[str(args.train)] == inputs_sha256[str(args.valid)]:
        err("train and validation inputs must differ (same file/hardlink "
            "or equal SHA256)")
        return 2
    try:
        n_train = count_extxyz_frames(args.train)
        n_valid = count_extxyz_frames(args.valid)
        out = prepare_outdir(args.out)
    except ValueError as exc:
        err(str(exc))
        return 2

    final_ckpt = out / "final.loupf"
    best_ckpt = out / "best.loupf"       # distinct paths by construction
    log_path = out / "fit.log"
    fit_argv = [
        str(args.bin),
        "--train-head", f"{args.head}={args.train}",
        "--valid-head", f"{args.head}={args.valid}",
        "--s1-kind", "1", "--s1-regime", str(args.regime),
        "--p-dim", "14", "--sw-mode", "2", "--coll", "0",
        "--tail-k", "0", "--tail-rc", "5.5",
    ] + basis_flags("sto") + geometry(zbl=args.zbl) + [   # r^2 preset
        "--epochs", str(args.epochs), "--batch", str(args.batch),
        "--eval-every", str(args.eval_every),
        "--lr", LR, "--lr-final", LR_FINAL, "--ema", "0.98",
        "--wE", WEIGHTS[0], "--wF", WEIGHTS[1], "--wS", WEIGHTS[2],
        "--seed", str(args.seed),
        "--save-ckpt", str(final_ckpt), "--save-best", str(best_ckpt),
    ]
    if args.init_trunk is not None:
        fit_argv += ["--init-trunk", args.init_trunk,
                     "--init-head", args.init_head]

    summary = {
        "head": args.head, "seed": args.seed, "regime": args.regime,
        "zbl": args.zbl,
        "epochs": args.epochs, "batch": args.batch,
        "eval_every": args.eval_every,
        "train": str(args.train), "valid": str(args.valid),
        "train_frames": n_train, "valid_frames": n_valid,
        "inputs_sha256": inputs_sha256,
        "init_trunk": args.init_trunk, "init_head": args.init_head,
        "argv": fit_argv, "log": str(log_path), "returncode": None,
        "status": "running", "problems": [],
        "epoch0_F_meV_per_A": None,
        "final_improved_over_epoch0": None,
        "best_improved_over_epoch0": None,
        "final": None, "best": None,
    }
    # Record counts/hashes/command BEFORE launch, then update in place.
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"[run ] head={args.head} seed={args.seed} regime={args.regime} "
          f"zbl={args.zbl} epochs={args.epochs} batch={args.batch}")
    print("       " + shlex.join(fit_argv))
    spawn_error = None
    rc = None
    try:
        with open(log_path, "w") as log:
            log.write("# cmd: " + shlex.join(fit_argv) + "\n")
            log.flush()
            rc = subprocess.run(fit_argv, stdout=log,
                                stderr=subprocess.STDOUT).returncode
    except OSError as exc:
        spawn_error = str(exc)

    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    epoch0_f, final, best = parse_log(text)
    problems = []
    if spawn_error:
        problems.append(f"failed to run trainer: {spawn_error}")
    if rc != 0:
        problems.append(f"trainer returncode={rc}")
    if not final_ckpt.is_file():
        problems.append("final checkpoint not produced")
    if not best_ckpt.is_file():
        problems.append("best checkpoint not produced")
    if final is None:
        problems.append("no final epoch line parsed")
    elif final["epoch"] != args.epochs:
        problems.append(f"final epoch {final['epoch']} != {args.epochs}")
    if best is None:
        problems.append("no *BEST* epoch line parsed (best weights untracked)")
    if epoch0_f is None:
        problems.append("no epoch-0 validation F parsed")
    for label, m in (("final", final), ("best", best)):
        if m is not None:
            for key in ("loss", "E_meV_per_atom", "F_meV_per_A", "S_meV_per_A3"):
                if m.get(key) is None:
                    problems.append(f"{label} {key} missing/nonfinite")

    def improved(m):
        if m is None or epoch0_f is None or m.get("F_meV_per_A") is None:
            return None
        return bool(m["F_meV_per_A"] < epoch0_f)

    # Finite but worse than epoch 0 is a valid trained result: record the
    # improved flag, never reject on it.
    summary.update({
        "returncode": rc,
        "status": "ok" if not problems else "failed",
        "problems": problems,
        "epoch0_F_meV_per_A": epoch0_f,
        "final_improved_over_epoch0": improved(final),
        "best_improved_over_epoch0": improved(best),
        "final": final, "best": best,
    })
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    if problems:
        for p in problems:
            print(f"[{summary['status']}] {p}")
    else:
        print(f"[ok] final(ep{final['epoch']} F={final['F_meV_per_A']:.3f} "
              f"E={final['E_meV_per_atom']:.3f} S={final['S_meV_per_A3']:.3f} "
              f"improved={summary['final_improved_over_epoch0']}) "
              f"best(ep{best['epoch']} F={best['F_meV_per_A']:.3f} "
              f"E={best['E_meV_per_atom']:.3f} S={best['S_meV_per_A3']:.3f} "
              f"improved={summary['best_improved_over_epoch0']}) "
              f"-> {out / 'summary.json'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
