# SPDX-License-Identifier: GPL-2.0-only
"""Development diagnostics only. A force threshold is not physics qualification."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / 'tools/loup_f_gate1'
sys.path.insert(0, str(GATE))
import paired_screen as paired

be = paired.be
sha256 = be.cf.sha256
MANIFEST = ROOT / 'docs/loup_f3r/BASELINES.json'
BASE = json.loads(MANIFEST.read_text())
HEADS = ('matpes', 'omat24')
SEEDS = (42, 43, 44)
ARMS = tuple(f'R{i}' for i in range(1, 7))
MASKS = {
    'general': ('omat24', 'general', 'all'),
    'rare': ('omat24', 'contact', 'heavy_rare_high'),
    'low': ('matpes', 'low_force', 'low'),
}


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def ledger(name):
    file = 'cross117_' + name + '.csv'
    path = ROOT / 'docs/loup_f' / file
    be.models.require_hash(path, BASE['docs_sha256'][file])
    return rows(path)


def baseline(cache):
    if set(BASE['fits']) != set(map(str, SEEDS)):
        raise ValueError('B0 must contain seeds 42, 43 and 44')
    return [cache / BASE['fits'][str(seed)] for seed in SEEDS]


def historical_fits(paths, arm):
    """Check the seed-to-final-checkpoint-to-prediction chain, not just RMSE."""
    models = ledger('models')
    selection = ledger('selection')
    metrics = []
    for seed, folder in zip(SEEDS, paths, strict=True):
        fit = f'{arm}-{seed}'
        entry, = [r for r in selection if r['arm'] == arm and int(r['seed']) == seed]
        be.models.require_hash(folder / 'final.loupf', entry['final_sha256'])
        be.models.require_hash(folder / 'train.log', entry['log_sha256'])
        values = {}
        for head in HEADS:
            record, = [r for r in models if r['fit'] == fit and r['head'] == head]
            if record['model_sha256'] != entry['final_sha256']:
                raise ValueError(f'{fit}: not the final EMA')
            be.models.require_hash(folder / f'{head}.csv', record['force_sha256'])
            values[head] = {k: float(entry[f'{head}_{k}_rmse_milli']) for k in 'EFS'}
        metrics.append(values)
    return metrics


def labels(xyz):
    return list(be.iread(xyz, format='extxyz', properties_parser=be.cf.properties))


def frame_predictions(path, frames):
    with path.open() as f:
        if f.readline().strip() != 'frame,atoms,energy_eV,xx,yy,zz,xy,xz,yz':
            raise ValueError(f'{path}: wrong stress convention')
        data = np.loadtxt(f, delimiter=',', ndmin=2, comments=None)
    n = np.asarray(list(map(len, frames)))
    if (data.shape != (len(n), 9) or not np.isfinite(data).all()
            or not np.array_equal(data[:, 0], np.arange(len(n))) or not np.array_equal(data[:, 1], n)):
        raise ValueError(f'{path}: missing, reordered or invalid predictions')
    return data[:, 2], data[:, 3:]


def properties(path, frames):
    """Match Gate 1's per-frame energy/atom and six-component stress residuals."""
    predicted_energy, predicted_stress = frame_predictions(path, frames)
    n = np.asarray(list(map(len, frames)))
    energy = np.array([a.get_potential_energy() for a in frames])
    stress = []
    for a in frames:
        # MatPES uses ASE Voigt. OMat24 uses row-major; take upper triangle.
        s = np.asarray(a.info['unused_stress']).reshape(-1)
        stress.append(s[[0, 1, 2, 5, 4, 3]] if s.size == 6 else s[[0, 4, 8, 1, 2, 5]])
    return dict(E=1000 * np.sqrt(np.mean(((predicted_energy - energy) / n) ** 2)),
                S=1000 * np.sqrt(np.mean((predicted_stress - stress) ** 2)))


def pilot_panel(frames):
    # The pilot validation split has no development masks. Reuse the identical
    # atom/label/order checks, but never mix these errors into paired.csv.
    from types import SimpleNamespace
    length = np.array(list(map(len, frames)))
    return SimpleNamespace(length=length, frame=np.repeat(np.arange(len(length)), length),
                           z=np.concatenate([a.numbers for a in frames]),
                           ref=np.concatenate([a.get_forces(apply_constraint=False) for a in frames]))


def pilot_force(folder, head, frames):
    panel = pilot_panel(frames)
    pred = paired.load(folder / f'{head}.csv', panel)
    return 1000 * np.sqrt(np.mean((pred - panel.ref) ** 2))


def pilot_scores(folder, head, frames):
    return dict(**properties(folder / f'{head}_frames.csv', frames), F=pilot_force(folder, head, frames))


def trends(candidate, control):
    result = {}
    for h in HEADS:
        for k, unit in [('E', 'meV_atom'), ('S', 'meV_A3')]:
            x, b = [np.array([fit[h][k] for fit in group]) for group in (candidate, control)]
            # B0 E and S are published to two and three decimals, respectively.
            half_unit = 0.005 if k == 'E' else 0.0005
            result[f'{h}_{k}_{unit}'] = dict(
                candidate=x.tolist(), B0=b.tolist(), delta=(x - b).tolist(),
                worse_beyond_B0_rounding=int(np.count_nonzero(x > b + half_unit)),
                pooled_delta=np.sqrt(np.mean(x ** 2)) - np.sqrt(np.mean(b ** 2)))
    return result


def thresholds(table, fits, name):
    limits = BASE['primary_delta_max_meV_A']
    result = {}
    for i, (metric, key) in enumerate(MASKS.items()):
        def row(model):
            match, = [r for r in table if r['model'] == model and r['support'] == 'full'
                      and (r['head'], r['stratum'], r['subset']) == key]
            if match['baseline'] != 'B0' or int(match['fits']) != len(SEEDS):
                raise ValueError('Wrong baseline or seed count')
            return match
        b = float(row('B0')['RMSE_meV_A'])
        if round(b, 2) != BASE['primary_rmse_meV_A']['B0'][i]:
            raise ValueError(f'{metric}: B0 does not reproduce the frozen control')
        candidate = row(name)
        delta = float(candidate['delta_RMSE'])
        def by_seed(model):
            values = [r for r in fits if r['model'] == model and r['support'] == 'full'
                      and (r['head'], r['stratum'], r['subset']) == key]
            if [int(r['fit']) for r in values] != list(range(len(SEEDS))):
                raise ValueError(f'{model}: missing or unordered paired fits')
            return np.array([float(r['RMSE_meV_A']) for r in values])
        per_seed = by_seed(name) - by_seed('B0')
        result[metric] = dict(B0=b, RMSE=float(candidate['RMSE_meV_A']), delta=delta,
                              CI95=[float(candidate[k]) for k in ('lo95_RMSE', 'hi95_RMSE')],
                              delta_by_seed=dict(zip(SEEDS, per_seed.tolist(), strict=True)),
                              nonincreasing_seeds=int(np.count_nonzero(per_seed <= 0)),
                              exploratory_maximum=limits[metric], within_margin=delta <= limits[metric],
                              improved=delta < 0, nonincreasing=delta <= 0)
    return result


def compare(cache, out, paths, metrics):
    control = baseline(cache)
    reference = historical_fits(control, BASE['arm'])
    groups = {'B0': control, **paths}
    folders = [p.resolve(strict=True) for group in groups.values() for p in group]
    if (any(len(group) != len(SEEDS) for group in groups.values()) or len(folders) != len(set(folders))
            or any(',' in str(p) for p in folders)):
        raise ValueError('Require distinct, unambiguous prediction paths per arm and seed')
    entries = [name + '=' + ','.join(map(str, group)) for name, group in groups.items()]
    subprocess.run([sys.executable, '-B', GATE / 'paired_screen.py', '--panel', cache / BASE['development'],
                    '--outdir', out, *entries], check=True)
    table, fits = rows(out / 'paired.csv'), rows(out / 'force.csv')
    report = {}
    for arm in paths:
        force = thresholds(table, fits, arm)
        es = trends(metrics[arm], reference)
        exploratory = all(r['within_margin'] for r in force.values())
        report[arm] = dict(force_meV_A=force, exploratory_force_only=exploratory,
                           force_with_low_nonincreasing=exploratory and force['low']['nonincreasing'],
                           low_nonincreasing_all_seeds=force['low']['nonincreasing_seeds'] == len(SEEDS),
                           energy_stress=es, worse_all_seeds=[key for key, r in es.items()
                                                            if r['worse_beyond_B0_rounding'] == len(SEEDS)])
    return report


def replay(cache, out):
    """CPU regression against the published V35 adaptive comparison (NOT F3R)."""
    arm = 'spline115m9'
    paths = [cache / f'loup-f-refine/{run}/results/{arm}-{seed}'
             for seed, run in zip(SEEDS, ('v116', 'a116', 'v116'), strict=True)]
    result = compare(cache, out, {arm: paths}, {arm: historical_fits(paths, arm)})
    expected = ledger('paired')
    for row, ref in zip(rows(out / 'paired.csv'), expected, strict=True):
        for key, value in ref.items():
            if key in ('baseline', 'model'):
                value = {'cubic': 'B0', 'variant': arm}[value]
            if row[key] != value and not np.isclose(float(row[key]), float(value), rtol=0, atol=1e-10):
                raise ValueError(f'cross117 mismatch: {key}: {row[key]} vs {value}')
    return result
