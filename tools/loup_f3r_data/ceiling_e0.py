#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Post-fit diagnostic only; consumes signed native V44 residuals, never edits models.

Wu et al., https://arxiv.org/abs/2612.16718 Supplement S1H (terminal shifts).
OMat24 TRAIN only, https://arxiv.org/abs/2410.12771. See CEILING_E0.md.
"""
import argparse
import csv
import hashlib
import json
from math import gcd
import os
from pathlib import Path
import re

import numpy as np

from scale_base import HOME, digest, pinned, require

DATA = HOME/'loup-f3r-ceiling-v1'
MANIFEST = '88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84'
RUN = HOME/'loup-f3r-ceiling-run-v1'
ARMS = ('C', 'P')
SEEDS = (42, 43, 44)
CELLS = [(a, s) for a in ARMS for s in SEEDS]
METHODS = ('native', 'ls', 'irls')
METRICS = ('MAE', 'RMSE')
ELEMENT = re.compile(r'([A-Z][a-z]?)([1-9][0-9]*)')
TOL_MEV = 0.01
FLOOR_EV = 1e-8
STEPS = 30


def load(path, sha):
    return json.loads(pinned(path, sha).read_text())


def panel(manifest, label, symbols):
    train = label == 'fit-16384'
    n = 16384 if train else 2048
    filename = label+'.csv'
    summary = manifest['sets'][label]
    counts = np.zeros((n,len(symbols)), dtype=np.int32)
    identities = {k:set() for k in ('uid','parent','stem','tag','reduced_formula','raw_mic_sha256')}
    formulas = []
    with pinned(DATA/filename, manifest['files'][filename]['sha256']).open(newline='') as f:
        for i,row in zip(range(n),csv.DictReader(f),strict=True):
            require(int(row['frame'])==i and row['file']==label+'.xyz' and float(row['weight'])==1 and
                    int(row['shell']) in ((256,2048,16384) if train else (0,)), 'wrong panel order or split')
            for k,values in identities.items():
                values.add(row[k])
            formula = row['reduced_formula']
            formulas.append(formula)
            fields = ELEMENT.findall(formula)
            require(fields and ''.join(z+c for z,c in fields)==formula and
                    [z for z,_ in fields]==sorted({z for z,_ in fields}), 'malformed reduced formula')
            size = int(row['sites'])
            values = [int(c) for _,c in fields]
            multiple,remainder = divmod(size,sum(values))
            require(gcd(*values)==1 and multiple>0 and not remainder, 'stoichiometry does not match site count')
            for z,c in fields:
                counts[i,symbols[z]] = int(c)*multiple
    require(len(identities['reduced_formula'])==n and len(identities['parent'])==n, 'duplicate formula or parent')
    sites = counts.sum(axis=0)
    require(summary['frames']==n and summary['sites']==sites.sum() and
            {z:int(sites[k]) for z,k in symbols.items() if sites[k]}==summary['element_sites'], 'composition drift')
    return counts, identities, formulas


def inputs(release):
    fits = {}
    for arm,seed in CELLS:
        name = f'B-{arm}-16384-{seed}'
        folder = RUN/'runs'/name
        fit = load(folder/'fit.json',release['fits'][name])
        require([fit[k] for k in ('name','arch','recipe','n','seed','prepared')]==
                [name,'B',arm,16384,seed,release['prepared']], 'unexpected run')
        files = fit['files']
        curve = fit['curve'][-1]
        require(curve['epoch']==32 and curve['updates']==4096 and
                files['epoch-32.loupf']==files['final.loupf'], 'not the terminal checkpoint')
        pinned(folder/'epoch-32.loupf',files['epoch-32.loupf'])
        cmd = load(folder/'commands.json',files['commands.json'])
        for side,label in [('fit','fit-16384'),('eval','eval')]:
            tag = f'E32-{side}'
            argv = cmd[tag]
            require(Path(argv[0]).name=='loup_f_forces' and argv[1:]==['epoch-32.loupf','omat24',
                    str(DATA/(label+'.xyz')),'--energy-residuals',tag+'-energy.csv'], 'wrong prediction source')
        fits[name] = fit
    return fits


def read_errors(path, atoms, native):
    with path.open() as f:
        require(f.readline().strip()=='frame,atoms,residual_eV_atom', 'wrong scalar units or schema')
        table = np.loadtxt(f, delimiter=',', ndmin=2, comments=None)
    require(table.shape==(len(atoms),3) and np.isfinite(table).all() and
            np.array_equal(table[:,0],np.arange(len(atoms))) and np.array_equal(table[:,1],atoms),
            'nonfinite, reordered or incomplete scalar predictions')
    r = table[:,2]
    rmse = 1000*np.sqrt(np.mean(r*r))
    require(0<=native<np.inf and abs(rmse-native)<=TOL_MEV, (path,rmse,native))
    return r, float(rmse-native)


def residuals(fits, side, atoms):
    y = np.empty((len(atoms),len(CELLS)))
    check = {}
    for j,(name,fit) in enumerate(fits.items()):
        file = f'E32-{side}-energy.csv'
        sha = fit['files'][file]
        native = fit['curve'][-1][side]['E']
        y[:,j],delta = read_errors(pinned(RUN/'runs'/name/file,sha),atoms,native)
        check[name] = dict(sidecar_sha256=sha,native_rmse=native,rmse_minus_log=delta)
    return y,check


def least_squares(x, y):
    delta,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
    require(rank==x.shape[1] and np.isfinite(delta).all(), 'rank-deficient or nonfinite reference fit')
    return delta


def shifts(x, y):
    """Signed additive shifts in eV per element. No monitor argument."""
    ls = least_squares(x,y)
    robust = ls.copy()
    weighted = np.empty_like(x)
    for j in range(y.shape[1]):
        for _ in range(STEPS):
            # Square root of the IRLS weight for an absolute residual.
            w = 1/np.sqrt(np.maximum(np.abs(y[:,j]-x@robust[:,j]),FLOOR_EV))
            np.multiply(x,w[:,None],out=weighted)
            robust[:,j] = least_squares(weighted,w*y[:,j])
    return -ls,-robust


def counterfactual(counts, x, y, corrections):
    n = counts.sum(axis=1,keepdims=True)
    results = [y]
    for shift in corrections:
        corrected = y + x@shift
        # Independent units check via total energy, including nonprimitive cells.
        np.testing.assert_allclose(corrected,(y*n + counts@shift)/n,rtol=1e-12,atol=1e-12)
        results.append(corrected)
    values = np.stack(results,axis=1).reshape(len(y),len(METHODS),len(ARMS),len(SEEDS))
    require(np.isfinite(values).all(), 'nonfinite shifted errors')
    return 1000*values


def scores(values, monitor_order=None):
    # Shape [frame, method, recipe, seed, metric]. Pool errors, not predictions.
    raw = np.stack((np.abs(values),values**2),axis=-1)
    def finalize(a):
        a[...,1] = np.sqrt(a[...,1])
        return a
    by_seed = finalize(raw.mean(axis=0))
    per_formula = raw.mean(axis=3)
    pooled = finalize(per_formula.mean(axis=0))
    result = dict(by_seed=by_seed.tolist(),pooled=pooled.tolist(),
                  delta_vs_native=(pooled[1:]-pooled[0]).tolist())
    if monitor_order is not None:
        n = len(raw)
        ordered = per_formula[monitor_order].reshape(n,-1)
        rng = np.random.default_rng(20261217)
        draws = np.empty((2000,*pooled.shape))
        mass = np.full(n,1/n)
        for block in draws.reshape(20,100,*pooled.shape):
            block[:] = (rng.multinomial(n,mass,100)@ordered/n).reshape(block.shape)
        finalize(draws)
        result['delta_interval95'] = np.quantile(draws[:,1:]-draws[:,:1],[.025,.975],axis=0).tolist()
    return result


def analyze(sha):
    manifest = load(DATA/'manifest.json',MANIFEST)
    release = load(RUN/'results/ceiling.json',sha)
    require(release['data']==MANIFEST and manifest['head']=='omat24' and len(release['fits'])==72,
            'wrong release or incomplete campaign')
    fits = inputs(release)
    # Vocabulary and all six coefficient vectors are fixed before opening any
    # monitor ledger or monitor residual. No smaller tiers or other heads.
    symbols = {z:i for i,z in enumerate(sorted(manifest['sets']['fit-16384']['element_sites']))}
    counts, train_keys,_ = panel(manifest,'fit-16384',symbols)
    atoms = counts.sum(axis=1)
    x = counts / atoms[:,None]
    y,fit_checks = residuals(fits,'fit',atoms)
    corrections = shifts(x,y)
    fit = scores(counterfactual(counts,x,y,corrections))
    counts, keys, formulas = panel(manifest,'eval',symbols)
    require(all(v.isdisjoint(train_keys[k]) for k,v in keys.items()), 'overlapping monitor')
    atoms = counts.sum(axis=1)
    y,eval_checks = residuals(fits,'eval',atoms)
    monitor = scores(counterfactual(counts,counts/atoms[:,None],y,corrections),np.argsort(formulas))
    return dict(scope='Post-fit diagnostic only. No official metric or checkpoint changes.',
                unit='meV/atom',methods=METHODS,recipes=ARMS,seeds=SEEDS,metrics=METRICS,
                axes='method,recipe,[seed],metric; differences omit native, intervals prepend [lower,upper]',
                frames=dict(fit=16384,monitor=2048),species=len(symbols),release_sha256=sha,data_sha256=MANIFEST,
                script_sha256=digest(Path(__file__)),steps=STEPS,floor_eV=FLOOR_EV,tolerance_meV=TOL_MEV,
                additive_shifts_sha256={k:hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
                                       for k,a in zip(METHODS[1:],corrections,strict=True)},
                checks=dict(fit=fit_checks,monitor=eval_checks),fit=fit,monitor=monitor)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('release',help='signed results/ceiling.json SHA-256')
    args = cli.parse_args()
    os.umask(0o077)
    require(Path.cwd().parent==HOME and os.environ.get('TMPDIR')==str(Path.cwd()) and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'private workstation CPU scratch only')
    out = Path('ceiling_e0.json')
    require(not out.exists(), 'need a fresh directory')
    report = analyze(args.release)
    payload = json.dumps(report,indent=2,allow_nan=False,sort_keys=True)+'\n'
    with out.open('x') as f:
        f.write(payload)
    print(out,digest(out))


if __name__=='__main__':
    main()
