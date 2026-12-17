#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen R6, reduced development only. Run under the workstation GPU guard."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

import report
from curve_fit import DRAWS, SPLIT, inputs, require
from curve_predict import verify
from curve_score import BUCKETS, MASKS, metrics, panels
from screen import HEADS, digests, run, save, sha256

CONTROLS = ('intact', 'joint', 'dynamic', 'both', 'static', 'joint_22', 'joint_except_22')
MODES = CONTROLS + ('mute_00', 'mute_02_22', 'keep_00', 'keep_01', 'keep_11', 'keep_02', 'keep_12',
                    'keep_low', 'keep_high', 'keep_high_high', 'keep_low_cross', 'keep_low_nonscalar',
                    'keep_low_scalar_out', 'keep_scalar_out')


def predict(driver, model, split, out):
    out.mkdir()
    for head in HEADS:
        run(out, [str(driver), '--mode', 'forces', '--precision', 'fp32', '--ckpt', str(model),
                  '--head', head, '--xyz', str(split / f'valid-{head}.xyz'),
                  '--properties', f'{head}_frames.csv'], f'{head}.csv')


def evaluate_seed(root, work, muter, driver, data, primary, seed, reuse):
    pinned = primary['fits'][str(seed)]['R6']
    last = pinned['checkpoints'][-1]
    folder = root / 'runs' / f'R6-{seed}'
    original = folder / 'ema-512.f3r'
    require(last['step'] == 512 and sha256(original) == last['ema'] == pinned['fit']['final']
            and verify(folder, 'R6', seed) == pinned['fit'], 'Changed fit or EMA')
    require(sha256(driver) == pinned['driver'] and sha256(folder/'inference.json') == pinned['inference_sha256'],
            'Changed inference driver or receipt')
    archive = folder / 'pred-512'
    require(digests(archive) == json.loads((folder/'inference.json').read_text())['predictions']['512'],
            'Archived predictions changed')
    work.mkdir()
    counts = subprocess.check_output([muter, original, work], text=True)
    changed = {k:int(v) for k,v in (row.split() for row in counts.splitlines())}
    # Expected ordered CG paths (all input parities) times 3 blocks x 24 channels.
    kept = dict(keep_00=4, keep_01=8, keep_11=12, keep_02=8, keep_12=24, joint_except_22=20,
                keep_low=76, keep_high=184, keep_high_high=72, keep_low_cross=16,
                keep_low_nonscalar=56, keep_low_scalar_out=6, keep_scalar_out=10)
    expected = dict(joint=260, dynamic=170, both=430, static=170, joint_22=20, mute_00=4, mute_02_22=28)
    expected.update({k:260-n for k,n in kept.items()})
    require(changed == {k:n*72 for k,n in expected.items()}, 'Wrong mute counts')
    models = {k:original if k == 'intact' else work / f'{k}.f3r' for k in MODES}
    hashes = {k:sha256(v) for k,v in models.items()}
    require(len(set(hashes.values())) == len(models), 'Duplicate intervention')
    intact, reload_rms, results, predictions = {}, {}, {}, {}
    for mode, model in models.items():
        if reuse and mode in CONTROLS:
            out = reuse / str(seed) / mode
        else:
            out = work / mode
            predict(driver, model, root/'split', out)
        errors, shifts = {}, {}
        for head, (frames,panel) in data.items():
            force = report.paired.load(out/f'{head}.csv', panel)
            err = force - panel.ref
            props = report.properties(out/f'{head}_frames.csv', frames)
            require(np.isfinite(list(props.values())).all(), 'Nonfinite energy or stress')
            if mode == 'intact':
                intact[head] = force
                frozen = report.paired.load(archive/f'{head}.csv', panel)
                reload_rms[head] = metrics(force-frozen)['rmse']
                props['F'] = metrics(err)['rmse']
                require(reload_rms[head] <= .01 and all(abs(v-last['full'][head][k]) <= .001
                        for k,v in props.items()), f'{head} intact EMA does not reproduce validation')
            for b in BUCKETS:
                if MASKS[b][0] != head:
                    continue
                mask = panel.masks[(*MASKS[b], 'slice')][0]
                errors[b] = metrics(err[mask])['rmse']
                shifts[b] = metrics((force-intact[head])[mask])['rmse']
                if mode == 'intact':
                    require(abs(errors[b]-last['masks'][b]['rmse']) <= .001, f'{b} intact mask changed')
        results[mode] = [[values[b] for b in BUCKETS] for values in (errors,shifts)]
        predictions[mode] = hashlib.sha256(json.dumps(digests(out),sort_keys=True).encode()).hexdigest()
    require(len(set(predictions.values())) == len(models), 'Duplicate prediction set')
    return dict(changed=changed, model_sha256=hashes, predictions_sha256=predictions,
                intact_vs_archived_component_rms=reload_rms), results


def summarize(values):
    # Equal-sized matched masks across seeds. Pool squared errors, not forces.
    raw = np.sqrt(np.mean(np.square(values),axis=0))
    return {name:np.round([rmse, rmse-raw[0,0], shift], 5).tolist()
            for name,(rmse,shift) in zip(MODES,raw,strict=True)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reuse', type=Path, help='reuse original controls after checking model and output hashes')
    for name in ('root','primary','muter','work'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    root, work = args.root.resolve(), args.work.resolve()
    driver = root/'md/build/loup_f3r_md/sm_89/loup_f3r_md'
    primary = json.loads(args.primary.read_text())
    meta = inputs(root/'split')
    require(primary['split_sha256'] == SPLIT and primary['inputs'] == meta['digests'], 'Wrong primary slice')
    data = panels(root,meta)
    work.mkdir()
    receipt = dict(scope='Frozen R6 EMA 512, development only; no refits or causal attribution.',
                   primary_sha256=sha256(args.primary), split_sha256=SPLIT, driver_sha256=sha256(driver),
                   muter_sha256=sha256(args.muter), masks=BUCKETS,
                   rows_meV_per_A=['RMSE','delta_RMSE_vs_intact','component_RMS_vs_intact'],
                   seeds={}, scores={})
    samples = []
    if args.reuse:
        first = args.reuse / 'screen_mute.json'
        controls = json.loads(first.read_text())
        receipt['original_controls_sha256'] = sha256(first)
    for seed in DRAWS:
        info, results = evaluate_seed(root,work/str(seed),args.muter.resolve(),driver,data,primary,seed,args.reuse)
        if args.reuse:
            orig = controls['seeds'][str(seed)]
            for key in ('model_sha256','predictions_sha256'):
                require(all(info[key][m] == orig[key][m] for m in CONTROLS), 'Changed original controls')
        receipt['seeds'][seed] = info
        values = [results[m] for m in MODES]
        samples.append(values)
        receipt['scores'][seed] = summarize([values])
    receipt['scores']['pooled'] = summarize(samples)
    inputs(root/'split')
    save(work/'screen_mute.json',receipt)
    print(json.dumps(receipt['scores']['pooled']))


if __name__ == '__main__':
    main()
