#!/usr/bin/env python3
"""Read-only OMat24 label and residual audit. Print JSON; no reranking or relabeling.

python benchmark_dft_audit.py CACHE oam-full dp-full [--tables docs/loup_f]
Requires ASE, NumPy and lmdb, the original 128k development provenance, and
cached corrected validation DBs (Barroso-Luque et al., arXiv:2410.12771,
DFT calculations; https://huggingface.co/datasets/facebook/OMAT24, CC BY 4.0).
The 0.5 and 2 eV/A³ diagnostics correspond to prepare_omat24.py (development)
and million_data/prepare.py (TRAIN) limits, not cuts on evaluation populations.
"""

import argparse
import csv
import json
from pathlib import Path
import zlib

import lmdb
import numpy as np
from ase.io import iread

import benchmark_external as bench
import compare_forces as cf
from benchmark_external_models import require_hash

# docs/loup_f/balance_shards.csv: 241220/omat/val/rattled-{K}-subsampled.tar.gz,
# member rattled-{K}-subsampled/data.aselmdb. Keys are ASCII IDs, not ordinals.
RAW = {
    'val-300.aselmdb': '2baad54670f6816ae7f12c0c8094f022bb84b11d883509c118b9c4f7f6a3a41b',
    'val-500.aselmdb': 'b48f7e074463130ca14700dccb6b20d39495fb41688d762e740ed2b95f9c2e20',
    'val-1000.aselmdb': 'a8d36fbdf0cba838543cc7aad7b26c4e55d91cf860b1f1e5baf7bf19e803c21e',
}
DEV = '66404231232ca6c130a4592bf322c2369ca2c9d5e9f1da52b88f51263ff474a4'


def audit_raw(cache, panel):
    dev = cache / 'loup-f-large/omat24_128k'
    require_hash(dev / 'validation.xyz', DEV)
    frames = list(iread(dev / 'validation.xyz', format='extxyz', properties_parser=cf.properties))
    with (dev / 'provenance.json').open() as f:
        selected = json.load(f)['splits']['validation']['selected']
    wanted = [(r['source_zero_based'], a) for r, a in zip(panel.rows, panel.atoms, strict=True)]
    wanted.extend((f"{r['shard']}:{r['key']}", a) for r, a in zip(selected, frames, strict=True))
    if len(set(key for key, _ in wanted)) != len(wanted):
        raise ValueError('Repeated source key across development and evaluation')
    fields, data_fields, counts = set(), set(), {}
    max_disp = 0.
    for name, digest in RAW.items():
        path = cache / 'loup-f-qualify/Prototype' / name
        require_hash(path, digest)
        counts[name] = 0
        with lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False) as db, db.begin() as txn:
            for source, a in wanted:
                shard, key = source.split(':')
                if shard != name:
                    continue
                raw = json.loads(zlib.decompress(txn.get(key.encode('ascii'))))
                data = raw['data']
                fields.update(raw)
                data_fields.update(data)
                fields.update(raw['calculator_parameters'])
                # Compare the complete symmetric expansion, not only its diagonal.
                s9 = np.asarray(raw['stress'])[[0, 5, 4, 5, 1, 3, 4, 3, 2]]
                if (data['sid'] != a.info['sid'] or data['task_type'] != 'Static'
                        or not np.array_equal(a.pbc, raw['pbc']) or not np.array_equal(a.numbers, raw['numbers'])
                        or not np.array_equal(a.cell.array, raw['cell']) or raw['energy'] != a.get_potential_energy()
                        or not np.array_equal(a.get_forces(apply_constraint=False), raw['forces'])
                        or not np.array_equal(a.info['unused_stress'], s9)):
                    raise ValueError(f'Raw row mismatch: {source}')
                d = a.positions - raw['positions']
                d -= np.rint(d @ np.linalg.inv(a.cell.array)) @ a.cell.array
                max_disp = max(max_disp, float(np.max(np.abs(d))))
                counts[name] += 1
    if sum(counts.values()) != len(wanted) or max_disp > 1e-9:
        raise ValueError('Missing raw records or nonperiodic displacement')
    return dict(raw_sha256=RAW, exact_EFS_rows=counts, max_wrapped_delta_A=max_disp,
                fields=sorted(fields), data_fields=sorted(data_fields), dev_frames=len(frames),
                dev_max_abs_stress_eV_A3=max(float(np.abs(a.info['unused_stress']).max()) for a in frames),
                dev_peak_force_eV_A=max(float(np.linalg.norm(a.get_forces(), axis=1).max()) for a in frames))


def load_force(path, digest, p):
    require_hash(path, digest)
    with path.open() as f:
        header = next(line for line in f if not line.startswith('#'))
        a = np.loadtxt(f, delimiter=',')
    atom = np.arange(len(p.z)) - np.repeat(p.length.cumsum() - p.length, p.length)
    if (header.strip() != cf.COLUMNS or not np.isfinite(a).all() or not np.array_equal(a[:, 0], p.frame)
            or not np.array_equal(a[:, 1], atom) or not np.array_equal(a[:, 2], p.z)
            or not np.array_equal(a[:, 3:6], p.ref)):
        raise ValueError(f'{path}: wrong atom identity or force label')
    return np.bincount(p.frame, weights=np.sum((a[:, 6:] - p.ref)**2, axis=1))


def load_external(folder, p):
    meta = json.loads((folder / 'provenance.json').read_text())
    if meta['smoke'] or meta['xyz_sha256']['omat24'] != bench.XYZ['omat24']:
        raise ValueError(f'{folder}: not a complete matched run')
    for name, info in meta['models'].items():
        report = info['omat24']
        path = folder / name / 'omat24_frames.csv'
        require_hash(path, report['frame_sha256'])
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for i, (row, r) in enumerate(zip(rows, p.rows, strict=True)):
            if any(row[k] != r[k] for k in ('uid', 'stratum', 'frame')) or int(row['atoms']) != p.length[i]:
                raise ValueError(f'{path}: frame mismatch {i}')
        def stress(prefix):
            return np.array([[float(r[f'{prefix}stress_{v}_eV_A3']) for v in bench.VOIGT] for r in rows])
        pred = stress('pred_')
        if not np.array_equal(stress(''), p.stress) or not np.isfinite(pred).all():
            raise ValueError(f'{path}: stress label mismatch or non-finite prediction')
        yield name, pred, load_force(path.with_name('omat24.csv'), report['pred_sha256'], p)


def summarize(cache, tables, runs):
    p = bench.Panel(cache / 'loup-f-long120/panel/omat24.xyz', 'omat24',
                    bench.table(tables, 'long120_blind.csv'), bench.table(tables, 'million_coverage.csv'))
    raw = audit_raw(cache, p)
    s = p.stress
    stress_max = np.max(np.abs(s), axis=1)
    contact = np.array([r['stratum'] == 'contact' for r in p.rows])
    lanthanide = np.bincount(p.frame, weights=(p.z >= 57) & (p.z <= 71)) > 0
    # Exploratory, not an exclusion rule: at least one of these elements occurs
    # in each of the eight largest reference stresses on this panel.
    ce_eu_gd = np.bincount(p.frame, weights=np.isin(p.z, [58, 63, 64])) > 0
    drift = np.add.reduceat(p.ref, p.length.cumsum() - p.length, axis=0) / p.length[:, None]
    groups = {'general': ~contact, 'contact': contact, 'La_Lu_present': lanthanide,
              'Ce_Eu_Gd_present_posthoc': ce_eu_gd,
              **{f'max_abs_S_gt_{v}': stress_max > v for v in (0.5, 1, 2)}}
    counts = {k: dict(frames=int(g.sum()), atoms=int(p.length[g].sum()), contact=int(contact[g].sum()),
                      La_Lu_present=int(lanthanide[g].sum()), Ce_Eu_Gd_present=int(ce_eu_gd[g].sum()))
              for k, g in groups.items()}
    # Partition contributions to full sums of squares; no frames removed.
    def shares(sse):
        return {k: 100 * sse[g].sum() / sse.sum() for k, g in groups.items()}
    force, stress, native_stress = {}, {}, {}
    for row in bench.table(tables, 'million_native.csv'):
        if row['head'] == 'omat24' and row['model'] in ('control-best', 'wide-best'):
            name = row['model']
            file = cache / 'loup-f-million/pred' / name.split('-')[0] / 'best/omat24.csv'
            force[name] = load_force(file, row['force_sha256'], p)
            native_stress[name] = float(row['S_meV_A3'])  # aggregate only; no native per-frame S dump
    for folder in runs:
        for name, pred, fs in load_external(folder, p):
            if name in force:
                raise ValueError(f'Duplicate model: {name}')
            force[name], stress[name] = fs, pred
    results = {}
    for name, fs in force.items():
        metrics = dict(F_RMSE_meV_A=1000 * np.sqrt(fs.sum() / p.ref.size), F_SSE_pct=shares(fs))
        if name in native_stress:
            metrics['archived_S_RMSE_meV_A3'] = native_stress[name]
        if name in stress:
            pred = stress[name]
            d = pred - s
            ss = np.sum(d*d, axis=1)
            metrics.update(S_RMSE_meV_A3=1000 * np.sqrt(ss.sum() / s.size), S_SSE_pct=shares(ss),
                           hydrostatic_SSE_pct=100 * np.sum(d[:, :3].sum(axis=1)**2) / (3 * ss.sum()),
                           S_MAE_meV_A3=1000 * np.abs(d).mean(),
                           negated_label_MAE_meV_A3=1000 * np.abs(pred + s).mean(),
                           label_as_GPa_MAE_meV_A3=1000 * np.abs(pred - s / 160.2176634).mean(),
                           label_as_VASP_kbar_MAE_meV_A3=1000 * np.abs(pred + s * (0.1 / 160.2176634)).mean(),
                           median_frame_RMS_meV_A3=1000 * np.median(np.sqrt(ss / 6)),
                           worst_stress_frame=int(ss.argmax()), worst_force_frame=int(fs.argmax()))
        results[name] = metrics
    worst = []
    for i in np.argsort(-stress_max)[:12]:
        r = p.rows[i]
        worst.append(dict(frame=int(i), uid=r['uid'], source=r['source_zero_based'], formula=r['reduced_formula'],
                          stratum=r['stratum'], min_A=float(r['min_A']), peak_eV_A=float(r['peak_eVA']),
                          trace_over_3_eV_A3=s[i, :3].mean(),
                          predicted_trace_over_3_eV_A3={k: v[i, :3].mean() for k, v in stress.items()},
                          frame_F_RMSE_meV_A={k: 1000 * np.sqrt(v[i] / (3*p.length[i])) for k, v in force.items()}))
    return dict(raw=raw, xyz_sha256=bench.XYZ['omat24'], frames=len(s), atoms=len(p.z),
                max_abs_mean_force_component_eV_A=np.abs(drift).max(), groups=counts, dev_xyz_sha256=DEV,
                interpretation='All scores use original eV/A and eV/A^3 labels. Negation and unit alternatives '
                               'are diagnostics only. Group SSE shares overlap. Raw SCF convergence not recorded.',
                models=results, highest_abs_reference_stress=worst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cache', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--tables', type=Path, default=Path(__file__).resolve().parents[2] / 'docs/loup_f')
    args = parser.parse_args()
    print(json.dumps(summarize(args.cache, args.tables, args.runs), indent=2, allow_nan=False))
