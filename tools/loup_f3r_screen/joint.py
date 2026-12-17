#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fresh V35 versus V35 + projected bond joint. Development only, no selection.

The native source is a pinned Git archive of tools/loup_f_gate{0,1}. The
previous curve workspace stays read-only. Run fit under the workstation guard.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import tarfile
import time

import numpy as np

import curve_fit
import curve_score
from curve_split import BUCKETS, MASKS
from report import paired
from screen import HEADS, digests, fields, run, save, sha256

SEEDS = (42, 43, 44)
DIRECTIONAL = ('B0', 'H')
SCALAR = ('B0', 'S')
PRE_P14 = ('B0', 'P')
REPORT = {DIRECTIONAL:'screen_joint.json', SCALAR:'screen_joint_scalar.json',
          PRE_P14:'screen_joint_pre_p14.json'}
REPEAT = 'B0-repeat'
BASE_PARAMS = 693492
CURVE = 'cfee157acbb9d2a3bf6610cbfa3d719c5093917cd23fdec9a78a885baba04f69'
GATE = Path('tools/loup_f_gate1')
TARGETS = ('loup_f_train', 'loup_f_forces')
require = curve_fit.require


def load(path):
    return json.loads(path.read_text())


def build(root, pin, curve, arms):
    # Never compile out of the shared working tree or reuse a previous build.
    src = root/'native'
    src.mkdir()
    archive = root/'source.tar'
    with tarfile.open(archive, 'r:') as tar:
        require(re.fullmatch('[0-9a-f]{40}', pin) and tar.pax_headers.get('comment') == pin, 'Wrong Git archive')
        for entry in tar:
            require((entry.isfile() or entry.isdir()) and '..' not in Path(entry.name).parts
                    and not entry.name.startswith('/') and '/bin/' not in entry.name, 'Unexpected archive entry')
            tar.extract(entry, path=src, filter='data')
    cmd = ['make', '-j2', '-C', str(src/GATE), 'ARCH=sm_89', *['bin/'+t for t in TARGETS]]
    run(root, cmd, 'build.log')
    # An independent native CPU shuffle provides the third expected draw before fitting.
    oracle = curve/'gym/src/train/f3r/build/f3r_train'
    previous = load(curve/'screen_curve.json')
    require(sha256(oracle) == previous['fits']['42']['R6']['trainer'], 'Changed draw oracle')
    data = [x for h in HEADS for x in ('--train-head', f'{h}={curve}/split/train-{h}.xyz')]
    draw = [str(oracle), *data, '--batch', '16', '--epochs', '4', '--epoch-samples', '2048',
            '--seed', '44', '--draw-seed', '44', '--draw-only']
    run(root, draw, 'draw44.log')
    text = (root/'draw44.log').read_text()
    hashes = [r['hash'] for r in fields(text,'Draw')]
    require(len(set(hashes)) == 4, 'Incomplete third draw')
    native = src/GATE/'bin'
    save(root/'build.json', dict(pin=pin, candidate=arms[1], archive=sha256(archive), make=cmd,
                                 build_log=sha256(root/'build.log'),
                                 binaries={t:sha256(native/t) for t in TARGETS}, oracle=sha256(oracle), draw=draw,
                                 draws={**curve_fit.DRAWS,44:hashes}, script=sha256(Path(__file__))))


def recipe(root, curve, seed, arm, arms):
    # Replace only the executable and add the two audit/ablation controls.
    args = curve_fit.command(curve, curve.parent, seed, 'B0')
    args[0] = str(root/'native'/GATE/'bin'/TARGETS[0])
    flag = {DIRECTIONAL:'--bond-joint', SCALAR:'--scalar-joint', PRE_P14:'--site-joint'}[arms]
    return [*args, '--save-epochs', 'epoch-', flag, str(int(arm == arms[1]))]


def payload(path, version, size):
    # Gate1 checkpoint tail is int32 count, live doubles, then EMA doubles.
    offset = path.stat().st_size - 16*size
    with path.open('rb') as f:
        require(f.read(12) == struct.pack('<8sI', f'LOUPFV{version}'.encode(), version), 'Wrong checkpoint version')
        f.seek(offset-4)
        require(struct.unpack('<i', f.read(4))[0] == size, 'Wrong parameter count')
    a = np.memmap(path, mode='r', dtype='<f8', offset=offset, shape=(2, size))
    require(np.isfinite(a).all(), 'Nonfinite fitted parameters')
    # Compare both live and EMA prefixes byte-for-byte via digests. Preserve
    # historical tiny payloads on replay; do not ship V42 parameter arrays.
    shared = [hashlib.sha256(v[:BASE_PARAMS]).hexdigest() for v in a]
    if version == 42:
        return dict(shared=shared, joint=[hashlib.sha256(v[BASE_PARAMS:]).hexdigest() for v in a],
                    amplitudes=a[:,BASE_PARAMS:BASE_PARAMS+4].tolist(), appended=size-BASE_PARAMS)
    return dict(shared=shared, joint=a[:, BASE_PARAMS:].tolist())


def audit(folder, arm, draws, arms):
    text = (folder/'train.log').read_text()
    version, extra = {'H':(40,8), 'S':(41,12), 'P':(42,964)}.get(arm,(35,0))
    count = BASE_PARAMS + extra
    require(f'params={count} | train=2048 valid=288 test=0' in text and
            '[Mode] fresh training' in text and '[SOAP] centered projected variance' in text and
            '[Budget] pair_context=0 message_pass=0 epoch_samples=2048 updates=512' in text and
            '[Loss] force_sites=12 force_huber_RMS_eV_A=0' in text and '[Checkpoint] Saved final.loupf [OK]' in text
            and f'[S2] Bond joint={int(version == 40)}' in text, 'Different recipe, capacity or joint switch')
    if arms != DIRECTIONAL:
        require(f'[S2] Scalar joint={int(version == 41)}' in text, 'Wrong scalar switch')
    if arms == PRE_P14:
        require(f'[S1] Site joint={int(version == 42)}' in text, 'Wrong pre-compression switch')
    observed = fields(text, 'Draw')
    require([(int(r['epoch']),r['hash']) for r in observed] == list(enumerate(draws, 1)), 'Wrong draw')
    valid = curve_score.native_epochs(text,'B0',4)
    work = fields(text, 'Work')
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)', text)
    require(len(losses) == len(work) == 4, 'Incomplete fit')
    checkpoints = []
    elapsed = 0
    for i, (w, (epoch, loss)) in enumerate(zip(work,losses,strict=True), 1):
        observed = [int(w[k]) for k in ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')]
        require(observed == [i,128*i,2048*i,30124*i,904934*i,904934*i,0] and int(epoch) == i,
                'Wrong cumulative exposure')
        require(float(w['train_s']) > elapsed, 'Noncumulative elapsed time')
        elapsed = float(w['train_s'])
        checkpoints.append(dict(step=128*i, train_s=elapsed, loss=float(loss), full=valid[i],
                                sha256=sha256(folder/f'epoch-{i}.loupf')))
    init = payload(folder/'epoch-0.loupf', version, count)
    final = payload(folder/'final.loupf', version, count)
    require(sha256(folder/'final.loupf') == checkpoints[-1]['sha256'], 'Terminal EMA mismatch')
    if extra:
        require(final['joint'][1] != init['joint'][1], 'Joint EMA did not move')
    if version == 42:
        fresh = np.array([.2,-.2,.2,-.2],dtype=np.float32)
        require(np.all(np.asarray(init['amplitudes']) == fresh), 'Wrong fresh site-joint amplitudes')
        require(final['amplitudes'][1] != init['amplitudes'][1], 'Site-joint EMA amplitudes did not move')
    return dict(initial=valid[0], init_payload=init, final_payload=final, checkpoints=checkpoints)


def fit(root, curve, build_info, arms):
    require(platform.node().split('.')[0] == 'leto', 'Wrong workstation')
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],
                                  text=True).strip()
    require('RTX 4000 Ada' in gpu, 'Wrong GPU')
    runs = root/'runs'
    runs.mkdir()
    order = [(s,a) for s in SEEDS for a in (reversed(arms) if s == 43 else arms)] + [(42, REPEAT)]
    save(root/'execution.json', dict(build=sha256(root/'build.json'), gpu=gpu, host=platform.node(), order=order,
                                     split=curve_fit.SPLIT, curve=CURVE))
    initial = {}
    for seed, arm in order:
        curve_fit.inputs(curve/'split')
        folder = runs/f'{arm}-{seed}'
        folder.mkdir()
        argv = recipe(root,curve,seed,arm,arms)
        save(folder/'command.json', argv)
        start = time.perf_counter()
        run(folder,argv,'train.log')
        wall = time.perf_counter()-start
        record = audit(folder,arm,build_info['draws'][str(seed)],arms)
        shared = record['init_payload']['shared']
        require(initial.setdefault(seed,shared) == shared, 'Old initial weights or EMA differ within pair')
        receipt = dict(wall_s=wall, final=record['checkpoints'][-1]['sha256'], files=digests(folder))
        save(folder/'fit.json', receipt)
        print('READY',folder/'final.loupf',receipt['final'],flush=True)
    # Complete the interleaved fits before doing any stand-alone prediction.
    driver = str(root/'native'/GATE/'bin'/TARGETS[1])
    for seed, arm in order:
        folder = runs/f'{arm}-{seed}'
        start = time.perf_counter()
        logs = {}
        for epoch in range(1,5):
            pred = folder/f'pred-{epoch}'
            pred.mkdir()
            model = folder/('final.loupf' if epoch == 4 else f'epoch-{epoch}.loupf')
            for head in HEADS:
                run(pred, [driver,str(model),head,str(curve/'split'/f'valid-{head}.xyz')], head+'.csv')
            logs[epoch] = dict(model=sha256(model), files=digests(pred))
        save(folder/'inference.json', dict(wall_s=time.perf_counter()-start, epochs=logs))


def collect(root, curve, data, seed, arm, draws, arms):
    folder = root/'runs'/f'{arm}-{seed}'
    receipt, predictions = load(folder/'fit.json'),load(folder/'inference.json')
    for name,value in receipt['files'].items():
        require(sha256(folder/name) == value, 'Training artifact changed')
    cmd = load(folder/'command.json')
    require(cmd == recipe(root,curve,seed,arm,arms), 'Unexpected training command')
    record = audit(folder, arm, draws, arms)
    require(record['checkpoints'][-1]['sha256'] == receipt['final'] and
            record['checkpoints'][-1]['train_s'] <= receipt['wall_s'], 'Terminal or timing mismatch')
    record.update(wall_s=receipt['wall_s'], final=receipt['final'], inference_s=predictions['wall_s'],
                  train_log=receipt['files']['train.log'], fit_sha256=sha256(folder/'fit.json'),
                  prediction_sha256=sha256(folder/'inference.json'))
    terminal = {}
    for epoch, point in enumerate(record['checkpoints'],1):
        folder_out = folder/f'pred-{epoch}'
        require(predictions['epochs'][str(epoch)] == dict(model=point['sha256'], files=digests(folder_out)),
                'Stale model or predictions')
        point['masks'] = {}
        for head, (_,panel) in data.items():
            err = paired.load(folder_out/f'{head}.csv',panel) - panel.ref
            full = curve_score.metrics(err)
            require(abs(point['full'][head]['F']-full['rmse']) <= .0051, 'Wrong EMA or validation subset')
            point['full'][head].update(F=full['rmse'],F_mae=full['mae'])
            for b in BUCKETS:
                if MASKS[b][0] == head:
                    mask, _ = panel.masks[(*MASKS[b],'slice')]
                    point['masks'][b] = curve_score.metrics(err[mask])
            if epoch == 4:
                terminal[head] = err
    return record, terminal


def contrasts(data, errors, arms):
    out = {}
    for bucket in BUCKETS:
        key = (*MASKS[bucket],'slice')
        panel = data[key[0]][1]
        mask = panel.masks[key][0]
        arrays = [np.stack([errors[s][arm][key[0]] for s in SEEDS]) for arm in arms]
        _, estimate = paired.paired(panel,key,arms,arrays)
        estimate['seed_deltas'] = [curve_score.metrics(y[mask])['rmse']-curve_score.metrics(x[mask])['rmse']
                                   for x,y in zip(*arrays,strict=True)]
        if bucket == 'rare':
            # This slice has exactly one frame per formula. Show both the
            # highest-leverage removal and the largest squared-error shares.
            labels, index = np.unique(panel.frame[mask],return_inverse=True)
            require(len(labels) == estimate['formulas'], 'Nonunique reduced formulas')
            sse = np.stack([np.bincount(index,(a[:,mask]**2).sum(axis=2).mean(axis=0)) for a in arrays])
            n = 3*np.bincount(index)
            omitted = 1000*np.sqrt((sse.sum(axis=1,keepdims=True)-sse)/(n.sum()-n))
            delta = omitted[1]-omitted[0]
            influence = {}
            for mode,i in [('largest_delta_change',np.argmax(abs(delta-estimate['delta_RMSE']))),
                           ('largest_B0',np.argmax(sse[0])),('largest_'+arms[1],np.argmax(sse[1]))]:
                row = panel.rows[labels[i]]
                influence[mode] = dict(formula=row['reduced_formula'],uid=row['uid'],
                                       shares=(sse[:,i]/sse.sum(axis=1)).tolist(),delta_without=delta[i])
            estimate['influence'] = influence
        out[bucket] = estimate
    return out


def difference(candidate, baseline):
    return dict(masks={b:candidate['masks'][b]['rmse']-baseline['masks'][b]['rmse'] for b in BUCKETS},
                full={h:{k:candidate['full'][h][k]-baseline['full'][h][k] for k in 'EFS'} for h in HEADS})


def score(root,curve,build_info,arms,verify):
    execution = load(root/'execution.json')
    require(execution['build'] == sha256(root/'build.json') and execution['split'] == curve_fit.SPLIT,
            'Different execution')
    historical = load(curve/'screen_curve.json')
    data = curve_score.panels(curve,curve_fit.inputs(curve/'split'))
    fits, errors, budgets, overlap, deltas = {}, {}, {}, {}, {}
    for seed in SEEDS:
        records, residuals = {}, {}
        for arm in arms:
            records[arm],residuals[arm] = collect(root,curve,data,seed,arm,build_info['draws'][str(seed)],arms)
        fits[seed],errors[seed] = records,residuals
        base,hybrid = (records[a] for a in arms)
        require(base['init_payload']['shared'] == hybrid['init_payload']['shared'], 'Different old payload')
        b,h = (records[a]['checkpoints'][-1] for a in arms)
        deltas[seed] = difference(h,b)
        achieved = max((x for x in hybrid['checkpoints'] if x['train_s'] <= b['train_s']),
                       key=lambda x:x['step'],default=None)
        budgets[seed] = dict(budget=b['train_s'], ratio=h['train_s']/b['train_s'],
                             attained=achieved['step'] if achieved else None,
                             attained_delta=difference(achieved,b) if achieved else None)
        if seed in curve_fit.DRAWS:
            past = historical['fits'][str(seed)]
            old = past['B0']['checkpoints'][-1]
            overlap[seed] = {'fresh_B0_minus_old_B0':difference(b,old),
                             arms[1]+'_minus_R6':difference(h,past['R6']['checkpoints'][-1]),
                             'identical_B0':base['final'] == past['B0']['fit']['final']}
    repeat,_ = collect(root,curve,data,42,REPEAT,build_info['draws']['42'],arms)
    original = fits[42]['B0']
    require(repeat['init_payload'] == original['init_payload'], 'Different repeat initialization')
    repeat.update(identical=repeat['final'] == original['final'],
                  delta=difference(repeat['checkpoints'][-1],original['checkpoints'][-1]))
    pooled = contrasts(data,errors,arms)
    checks = dict(limits=curve_score.LIMITS,
                  pooled=all(pooled[b]['delta_RMSE'] <= curve_score.LIMITS[b] for b in BUCKETS),
                  all_seeds=all(max(pooled[b]['seed_deltas']) <= curve_score.LIMITS[b] for b in BUCKETS),
                  train_cost=all(b['ratio'] <= 1.3 for b in budgets.values()),
                  systematic_ES_worsening=[(h,k) for h in HEADS for k in 'ES'
                                           if all(r['full'][h][k] > 0 for r in deltas.values())],
                  physics='separate, not qualified by this screen',promotion=False)
    result = dict(scope='Reduced DEVELOPMENT only. No scaling, model selection or inference-speed claims.',
                  execution=execution, build=build_info, split=curve_fit.inputs(curve/'split')['digests'],
                  commands={a:recipe(root,curve,42,a,arms) for a in arms},
                  exposure=dict(per_epoch=dict(updates=128,structures=2048,atoms=30124,s1_edges=904934,
                                               s2_edges=904934,tail_edges=0),epochs=4),
                  fits=fits, repeat42=repeat, final_deltas=deltas,
                  reached=budgets, historical=overlap, checks=checks)
    if arms == PRE_P14:
        # A sub-epoch overrun is not a speed-adjusted accuracy decision. Keep
        # exact costs alongside the observable (possibly truncated) boundary.
        for seed, row in budgets.items():
            row['seconds_minus_budget'] = fits[seed]['P']['checkpoints'][-1]['train_s'] - row['budget']
        result['time_rule'] = ('Last epoch completed within the paired B0 training budget. A miss shorter '
                               'than one epoch leaves different schedule phases, not a time-adjusted gate.')
    result[arms[1]+'_minus_B0'] = pooled
    output = root/REPORT[arms]
    if verify:
        require(json.loads(json.dumps(result,allow_nan=False)) == load(output), 'Archived result differs')
        print('Reproduced original result:',sha256(output))
        return
    save(output, result)
    print(checks, budgets, deltas, overlap, repeat['delta'])
    for b,r in pooled.items():
        print(b,r['delta_RMSE'],r['lo95_RMSE'],r['hi95_RMSE'],r.get('influence'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['build','fit','score','verify'])
    variant = cli.add_mutually_exclusive_group()
    variant.add_argument('--scalar',action='store_const',const=SCALAR,dest='arms',help='standalone scalar V41')
    variant.add_argument('--pre-p14',action='store_const',const=PRE_P14,dest='arms',help='pre-compression V42')
    cli.set_defaults(arms=DIRECTIONAL)
    cli.add_argument('root',type=Path)
    cli.add_argument('curve',type=Path, help='read-only historical curve workspace')
    cli.add_argument('pin',help='full native git commit SHA')
    args = cli.parse_args()
    root,curve = args.root.resolve(),args.curve.resolve()
    arms = args.arms
    require(sha256(curve/'screen_curve.json') == CURVE, 'Changed historical result')
    curve_fit.inputs(curve/'split')
    if args.stage == 'build':
        build(root,args.pin,curve,arms)
        return
    info = load(root/'build.json')
    require(info['pin'] == args.pin and info['archive'] == sha256(root/'source.tar') and
            info.get('candidate','H') == arms[1] and
            (args.stage == 'verify' or info['script'] == sha256(Path(__file__))) and
            info['binaries'] == {t:sha256(root/'native'/GATE/'bin'/t) for t in TARGETS}, 'Different build')
    if args.stage == 'fit':
        fit(root,curve,info,arms)
    else:
        score(root,curve,info,arms,args.stage == 'verify')


if __name__ == '__main__':
    main()
