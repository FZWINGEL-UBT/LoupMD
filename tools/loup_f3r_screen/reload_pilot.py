#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Four-frame FP32 vs FP64 replay of the archived six-arm pilot. No fitting."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

import report
from screen import ARMS, HEADS, ROOT, run, save, sha256

# Absolute FP32 limits of tools/loup_f3r_md/check.cu::precision, per frame.
LIMITS = dict(E_eV_atom=1e-5, F_RMS_eV_A=1e-5, S_max_eV_A3=1e-7, net_F_eV_A_atom=1e-5)


def errors(single, double, i, start, n):
    e, s, f = single
    e64, s64, f64 = double
    sl = slice(start, start + n)
    delta = f[sl] - f64[sl]
    return dict(E_eV_atom=abs(e[i] - e64[i]) / n, F_RMS_eV_A=np.sqrt(np.mean(delta ** 2)),
                S_max_eV_A3=np.max(np.abs(s[i] - s64[i])), net_F_eV_A_atom=np.max(np.abs(f[sl].mean(axis=0))),
                F_signed_eV_A=np.mean(delta * np.sign(f64[sl])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pilot', type=Path, help='original pilot directory containing all trained EMAs')
    cli.add_argument('out', type=Path, help='fresh output directory')
    cli.add_argument('--md', required=True, type=Path, help='integrated loup_f3r_md executable')
    cli.add_argument('--md-rev', required=True)
    args = cli.parse_args()
    pilot, md = (p.resolve(strict=True) for p in (args.pilot, args.md))
    reference = ROOT / 'docs/loup_f3r/screen_tiny.json'
    receipt = json.loads(reference.read_text())
    if json.loads((pilot / 'summary.json').read_text()) != receipt:
        raise ValueError('Not the recorded pilot')
    args.out.mkdir(parents=True)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                   '--format=csv,noheader'], text=True).strip()
    binary = sha256(md)
    records, failed = [], []
    start = perf_counter()
    for head in HEADS:
        xyz = pilot / f'valid-{head}.xyz'
        report.be.models.require_hash(xyz, receipt['plan']['evaluation'][head])
        frames = report.labels(xyz)
        panel = report.pilot_panel(frames)
        for arm in ARMS:
            fit = f'{arm}-42'
            ckpt = pilot / fit / 'final.f3r'
            report.be.models.require_hash(ckpt, receipt['final_ema_sha256'][fit])
            outputs = []
            for precision in ('fp32', 'fp64'):
                folder = args.out / fit / precision
                folder.mkdir(parents=True, exist_ok=True)
                props = f'{head}_frames.csv'
                run(folder, [str(md), '--mode', 'forces', '--precision', precision, '--ckpt', str(ckpt),
                             '--head', head, '--xyz', str(xyz), '--properties', props], f'{head}.csv')
                outputs.append((*report.frame_predictions(folder / props, frames),
                                report.paired.load(folder / f'{head}.csv', panel)))
            offset = 0
            for i, frame in enumerate(frames):
                delta = errors(*outputs, i, offset, len(frame))
                offset += len(frame)
                failures = [k for k, tol in LIMITS.items() if not delta[k] <= tol]
                records.append(dict(arm=arm, head=head, frame=i, atoms=len(frame), **delta))
                if failures:
                    failed.append(dict(arm=arm, head=head, frame=i, failed=failures))
    if sha256(md) != binary or len(records) != 24:
        raise ValueError('Changed binary or incomplete replay')
    result = dict(mode='tiny-EMA-replay-only', md_rev=args.md_rev, md_sha256=binary,
                  original_pilot=sha256(reference), host=platform.node(), gpu=gpu,
                  elapsed_seconds=perf_counter() - start, limits=LIMITS, failures=failed,
                  maxima={k: max(abs(r[k]) for r in records) for k in (*LIMITS, 'F_signed_eV_A')},
                  frames=records, qualification='four-frame precision diagnostic only; not a new fit or full suite')
    save(args.out / 'summary.json', result)
    print(result['maxima'], flush=True)
    if failed:
        raise SystemExit(f'FP32 vs FP64 failures: {failed}')


if __name__ == '__main__':
    main()
