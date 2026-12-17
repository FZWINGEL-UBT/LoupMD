#!/usr/bin/env python3
"""CPU single-point inference on the frozen million experiment, NOT MD timing.

From tools/loup_f_gate1, Python 3.12.12, g++ 11.4 on Linux x86-64:
  uv pip install --torch-backend=cpu torch==2.11.0+cpu numpy==2.2.6 ase==3.29.0 vesin==0.6.2 ilmlip==1.0.0
  python benchmark_external.py --panel CACHE/loup-f-long120/panel --weights models --fetch --outdir FRESH
The ilmlip 1.0.0 PyPI wheel SHA256 is ad8af8ea796396802613893dc9533f2214f239be00a1a7f504e8ef3984e38490.
For optional DP references replace ilmlip in the install with deepmd-kit==3.2.1
vesin-torch==0.6.2 e3nn==0.5.9 mpich==5.0.2 and add --models DPA4C-Nano-OMat24.
For GRACE use only numpy==2.2.6 ase==3.29.0 grace-runtime==0.1.4 and e.g.
--models GRACE-1L-OMAT GRACE-2L-OMAT-medium-base (academic non-commercial use
only; https://github.com/ICAMS/grace-runtime/blob/master/LICENSE.md).
Use --smoke for three single points per checkpoint without benchmark results.

Score all frames, then intersect each atom mask with the archived MACE export
coverage, never renumbering. MatPES is cross-domain and includes upstream train
rows; validation_low isolates its validation.parquet records. No assertion of
non-overlap with external pretraining. Absolute energies use unadjusted zeros.
"""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

import numpy as np
from ase.io import iread

import benchmark_external_models as models
import compare_forces as cf

TABLES = {
    'long120_blind.csv': '3bf39f1c94b7cb92b627a7ea68843e284f9a0293f49b9a3c69fec185833ea9c9',
    'million_coverage.csv': 'ef8e21f130375bc9b3c53d840188a16e5ac9b4daa2c1215b1bac216885446af7',
    'million_force.csv': 'fec4ea12a192d8b2853ffe90e99ee307770d91349e6efb19a80c02b10b45e499',
    'million_native.csv': 'baf9a63b83d25b6b2313131bf5e50b8b12e71665fc39824a615c4fe0610edb7c',
    'million_reference.csv': 'f0d64ba84a38fc802077ef81994aac73eae1267a1175da31fad81a8f1c472864',
}
XYZ = {
    'matpes': 'a9836b2ecc0f90019db4361ee67f578c517cc571d189f8f483b297d6500ec54b',
    'omat24': '5690975efd01c58038a437991269d22a8775be46dbe521e1e342fbd6d7291ba8',
}
BASELINES = {'wide-best', 'control-best', 'omat0-small', 'omat0-medium', 'matpes-pbe'}
VOIGT = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')


def table(folder, name):
    path = folder / name
    models.require_hash(path, TABLES[name])
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Panel:
    def __init__(self, path, head, blind, coverage):
        models.require_hash(path, XYZ[head])
        self.head = head
        self.atoms = list(iread(path, format='extxyz', properties_parser=cf.properties))
        self.rows = [r for r in blind if r['head'] == head]
        cover = [r for r in coverage if r['head'] == head]
        self.common = np.array([r['included'] == '1' for r in cover])
        n = len(self.atoms)
        self.length = np.array(list(map(len, self.atoms)))
        self.frame = np.repeat(np.arange(n), self.length)
        self.z = np.concatenate([a.numbers for a in self.atoms])
        self.ref = np.empty((len(self.frame), 3))
        self.energy = np.empty(n)
        self.stress = np.empty((n, 6))
        rare = np.zeros(len(self.frame), dtype=bool)
        start = 0
        for i, (a, row, c) in enumerate(zip(self.atoms, self.rows, cover, strict=True)):
            uid = a.info['matpes_id' if head == 'matpes' else 'sid']
            if (any(row[k] != c[k] for k in ('uid', 'frame', 'stratum')) or uid != row['uid']
                    or int(row['frame']) != i or int(row['sites']) != len(a) or not a.pbc.all()):
                raise ValueError(f'{path}: wrong frame, identity or PBC at {i}')
            self.energy[i] = a.get_potential_energy()
            # Native labels: MatPES ASE Voigt-6, OMat24 row-major 3x3.
            # Take the upper triangle as in DevBatch::upload, in ASE order.
            stress = np.asarray(a.info['unused_stress'])
            self.stress[i] = stress[[0, 4, 8, 5, 2, 1]] if stress.size == 9 else stress
            stop = start + len(a)
            self.ref[start:stop] = a.get_forces(apply_constraint=False)
            high = [int(x) for x in row['high_indices'].split()]
            rare[start:stop][high] = True
            start = stop
        norm = np.linalg.norm(self.ref, axis=1)
        if np.any(norm[rare] < 5) or not all(np.isfinite(v).all() for v in (self.energy, self.stress, norm)):
            raise ValueError(f'{path}: invalid labels or rare endpoints')
        self.masks = {}
        cats = np.array([r['stratum'] for r in self.rows])[self.frame]
        validation = np.array([r['source_zero_based'].startswith('validation.parquet:') for r in self.rows])
        for support, included in [('full', np.ones(n, dtype=bool)), ('common', self.common)]:
            keep = included[self.frame]
            for cat in np.unique(cats):
                use = keep & (cats == cat)
                subsets = {'all': use, 'low': use & (norm < 0.5)}
                if cat == 'low_force':
                    subsets['validation_only'] = use & validation[self.frame]
                    subsets['validation_low'] = subsets['validation_only'] & subsets['low']
                else:
                    subsets['high'] = use & (norm >= 5)
                    subsets['heavy_rare_high'] = use & rare
                for subset, mask in subsets.items():
                    if mask.any():
                        key = (head, cat, subset, support)
                        self.masks[key] = (mask, (len(np.unique(self.frame[mask])), int(mask.sum()),
                                                  len(np.unique(self.z[mask]))))

    def scores(self, model, pred):
        err = pred - self.ref
        for (head, cat, subset, support), (mask, (frames, atoms, elements)) in self.masks.items():
            s = cf.statistics(self.ref[mask], err[mask])
            yield dict(head=head, stratum=cat, subset=subset, support=support, frames=frames,
                       atoms=atoms, elements=elements, model=model, RMSE_meV_A=s['RMSE_meV_A'],
                       MAE_meV_A=s['MAE_meV_A'], P95_meV_A=s['p95_meV_A'], P99_meV_A=s['p99_meV_A'],
                       signed_meV_A=s['signed_mean_meV_A'], signed_along_ref_sign_meV_A=s['signed_along_ref_sign_meV_A'])


def baselines(folder, panels):
    """Use published validation-selected and native MACE rows, not best test rows."""
    force = [r for r in table(folder, 'million_force.csv') if r['model'] in BASELINES]
    native = [r for r in table(folder, 'million_native.csv') if r['model'] in BASELINES]
    for r in native + table(folder, 'million_reference.csv'):
        head = r['head']
        p = panels[head]
        use = p.common if 'coverage_sha256' in r else np.ones(len(p.atoms), dtype=bool)
        if (r['xyz_sha256'] != XYZ[head] or int(r['frames']) != use.sum() or int(r['atoms']) != p.length[use].sum()
                or r.get('coverage_sha256', TABLES['million_coverage.csv']) != TABLES['million_coverage.csv']):
            raise ValueError(f'{head}: different baseline inputs')
    expected = {(r['head'], r['stratum'], r['subset'], r['support']):
                tuple(int(r[k]) for k in ('frames', 'atoms', 'elements')) for r in force if r['model'] == 'wide-best'}
    if expected != {k: counts for p in panels.values() for k, (_, counts) in p.masks.items()}:
        raise ValueError('Force masks do not reproduce the published full/common populations')
    return force, native


def calculate(calc, atoms):
    # Direct call bypasses ASE property caching. The upstream calculators return
    # host arrays and tensile-positive stress (+dE/dstrain/V), not a virial.
    start = perf_counter_ns()
    calc.calculate(atoms, properties=['energy', 'forces', 'stress'])
    elapsed = perf_counter_ns() - start
    r = calc.results
    e, f, s = float(r['energy']), r['forces'], r['stress']
    if (f.shape != (len(atoms), 3) or s.shape != (6,) or not np.isfinite(e)
            or not np.isfinite(f).all() or not np.isfinite(s).all()):
        raise ValueError('Expected finite eV, (N,3) eV/A and (6,) ASE stress in eV/A^3')
    return e, f, s, elapsed


def smoke(calc, panels):
    # A matched example from each stratum. Never write these as a panel score.
    examples = []
    for h, p in panels.items():
        for cat in sorted({r['stratum'] for r in p.rows}):
            i = next(i for i, r in enumerate(p.rows) if p.common[i] and r['stratum'] == cat)
            e, f, s, _ = calculate(calc, p.atoms[i])
            ref = p.ref[p.frame == i]
            examples.append(dict(head=h, frame=i, uid=p.rows[i]['uid'], stratum=cat, energy_eV=e,
                                 stress_eV_A3=s.tolist(), forces=cf.statistics(ref, f - ref)))
    return examples


def benchmark(calc, info, p, out):
    model, h = info['model'], p.head
    pred, energies, stresses = np.empty_like(p.ref), np.empty_like(p.energy), np.empty_like(p.stress)
    elapsed = np.empty(len(p.atoms), dtype=np.int64)
    calculate(calc, p.atoms[-1])  # warm up with a different structure from frame zero
    start = 0
    for i, a in enumerate(p.atoms):
        stop = start + len(a)
        energies[i], pred[start:stop], stresses[i], elapsed[i] = calculate(calc, a)
        start = stop

    path = out / f'{h}.csv'
    with path.open('x', newline='') as f:
        for key in ('model', 'head', 'ckpt_sha256', 'engine'):
            print(f'# {key}={info[key]}', file=f)
        print(f'# xyz_sha256={XYZ[h]}\n# coverage_sha256={TABLES["million_coverage.csv"]}\n{cf.COLUMNS}', file=f)
        writer = csv.writer(f, lineterminator='\n')
        k = 0
        for i, a in enumerate(p.atoms):
            for j, z in enumerate(a.numbers):
                writer.writerow((i, j, z, *p.ref[k], *pred[k]))
                k += 1
    report = cf.score(path, p.atoms, XYZ[h], info['head'], info['ckpt_sha256'])
    if not np.isclose(report['overall']['RMSE_meV_A'], 1000 * np.sqrt(np.mean((pred - p.ref)**2)), rtol=1e-12):
        raise ValueError(f'{path}: force round-trip mismatch')
    frame_path = out / f'{h}_frames.csv'
    with frame_path.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['frame', 'uid', 'stratum', 'common', 'atoms', 'calculate_ns', 'energy_eV', 'pred_energy_eV',
                         *(f'{prefix}stress_{axis}_eV_A3' for prefix in ('', 'pred_') for axis in VOIGT)])
        for i, r in enumerate(p.rows):
            writer.writerow((i, r['uid'], r['stratum'], int(p.common[i]), p.length[i], elapsed[i], p.energy[i],
                             energies[i], *p.stress[i], *stresses[i]))
    report.update(frame_sha256=cf.sha256(frame_path), calculate_total_ns=int(elapsed.sum()),
                  calculate_median_ns=float(np.median(elapsed)))
    native = dict(model=model, head=h, atoms=len(pred), frames=len(p.atoms),
                  E_meV_atom=1000 * np.sqrt(np.mean(((energies - p.energy) / p.length)**2)),
                  F_meV_A=report['overall']['RMSE_meV_A'], S_meV_A3=1000 * np.sqrt(np.mean((stresses - p.stress)**2)),
                  checkpoint_sha256=info['ckpt_sha256'], xyz_sha256=XYZ[h], force_sha256=report['pred_sha256'],
                  efs_sha256=report['frame_sha256'])
    return p.scores(model, pred), native, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--tables', type=Path, default=Path(__file__).resolve().parents[2] / 'docs/loup_f')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=models.CHECKPOINTS, default=list(models.OAM))
    parser.add_argument('--fetch', action='store_true', help='download missing pinned files; otherwise offline')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error('specify each checkpoint once')
    blind = table(args.tables, 'long120_blind.csv')
    coverage = table(args.tables, 'million_coverage.csv')
    panels = {h: Panel(args.panel / f'{h}.xyz', h, blind, coverage) for h in XYZ}
    force, native = baselines(args.tables, panels)
    args.outdir.mkdir(parents=True, exist_ok=False)
    info = dict(smoke=args.smoke, host=platform.node(), python=platform.python_version(), device='cpu',
                tables=TABLES, xyz_sha256=XYZ, voigt=VOIGT, models={},
                code={Path(f).name: cf.sha256(Path(f)) for f in (__file__, models.__file__, cf.__file__)},
                timing='Uncached single-structure ASE calculate through CPU E/F/S return including neighbors; '
                       'one warmup per head, excluding loading, parsing, scoring and I/O. Not MD or GPU latency.',
                overlap='Pretraining overlap not excluded; MatPES includes train.parquet and is cross-domain.')
    for name in args.models:
        calc, record = models.load(name, args.weights, args.fetch)
        info['models'][name] = record
        if args.smoke:
            record['examples'] = smoke(calc, panels)
            print(name, record['engine'], 'smoke E (eV)', [r['energy_eV'] for r in record['examples']], flush=True)
        else:
            out = args.outdir / name
            out.mkdir()
            for h, p in panels.items():
                scores, efs, record[h] = benchmark(calc, record, p, out)
                force.extend(scores)
                native.append(efs)
                print(name, h, 'full-head F RMSE (meV/A)', efs['F_meV_A'], flush=True)
        del calc
    if not args.smoke:
        write_csv(args.outdir / 'force.csv', force)
        write_csv(args.outdir / 'efs.csv', native)
        info['summary_sha256'] = {k: cf.sha256(args.outdir / k) for k in ('force.csv', 'efs.csv')}
    (args.outdir / 'provenance.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
