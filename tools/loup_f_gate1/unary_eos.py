#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Development probe: cubic elemental energy curves, pressures and phase ordering.

Use the 63-element roster of Tahmasbi et al., doi:10.1038/s41524-026-02251-2
(doi:10.14278/rodare.4596), NOT the zero energies/forces in their input XYZ.
DFT is Bosoni et al., doi:10.1038/s42254-023-00655-3, ACWF VASP PBE. Rebuild
ideal primitive cells at the actual seven VASP volumes (±6%, not ±12%).
Unconstrained spin-polarized training data need not share this energy surface.
This panel is not claimed to be formula-, prototype- or training-disjoint.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.data import atomic_numbers
from ase.units import GPa
from benchmark_external_models import load, require_hash, sha256

SOURCE = ('https://raw.githubusercontent.com/aiidateam/acwf-verification-scripts/'
          'fdb6adf581b6393e749a8cf3d6379dc3d74984c3/acwf_paper_plots/code-data/'
          'results-unaries-verification-PBE-v1-vasp.json')
DIGEST = '8651f8f770f8d28f4fdcf76ba74754ee73a6e2cfc07c429c12c8ac57656a559a'
ELEMENTS = ('Ag Al As Au B Ba Be Bi Br C Ca Cd Cl Co Cr Cs Cu F Fe Ga Ge H Hf Hg I In Ir K Li Mg '
            'Mn Mo N Na Nb Ni O Os P Pb Pd Pt Rb Re Rh Ru S Sb Sc Se Si Sn Sr Ta Tc Te Ti Tl V W '
            'Y Zn Zr').split()
PHASES = ('BCC', 'Diamond', 'FCC', 'SC')
FIELDS = ('frame', 'atoms', 'Z', 'volume_A3', 'energy_eV', 'pressure_eV_A3', 'force_rms_eV_A')


def reference(path):
    require_hash(path, DIGEST)
    data = json.loads(path.read_text())
    for element in ELEMENTS:
        for phase in PHASES:
            key = f'{element}-X/{phase}'
            v, energy = np.asarray(data['eos_data'][key]).T
            # These ACWF stresses are compression-positive in eV/Å³, unlike ASE.
            vs, stress = zip(*data['stress_data'][key], strict=True)
            n = data['num_atoms_in_sim_cell'][key]
            if not (np.allclose(v, vs) and np.allclose(v/v[3], np.linspace(.94, 1.06, 7))
                    and n == (2 if phase == 'Diamond' else 1)):
                raise ValueError(f'{key}: inconsistent ACWF series')
            yield element, phase, n, v, energy, np.trace(stress, axis1=1, axis2=2)/3


def structures(path):
    for symbol, phase, n, volumes, _, _ in reference(path):
        atoms = bulk(symbol, phase.lower(), a=1.)
        if len(atoms) != n:
            raise ValueError(f'{symbol}: expected primitive {phase}')
        for volume in volumes:
            frame = atoms.copy()
            frame.set_cell(atoms.cell * np.cbrt(volume/atoms.get_volume()), scale_atoms=True)
            yield frame


def prepare(source, path):
    with path.open('x') as out:
        for frame in structures(source):
            cell = ' '.join(map(str, frame.cell.array.ravel().tolist()))
            print(len(frame), file=out)
            print(f'Lattice="{cell}" Properties=species:S:1:pos:R:3 pbc="T T T"', file=out)
            for atom in frame:
                print(atom.symbol, *atom.position.tolist(), file=out)


def external(source, name, folder, path):
    calc, meta = load(name, folder, fetch=False)
    with path.open('x', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(FIELDS)
        for i, frame in enumerate(structures(source)):
            frame.calc = calc
            w.writerow([i, len(frame), frame.numbers[0], frame.get_volume(), frame.get_potential_energy(),
                        -np.mean(frame.get_stress()[:3]), np.sqrt(np.mean(frame.get_forces()**2))])
    print(name, meta['ckpt_sha256'], sha256(path))


def minimum(volumes, energies):
    # Third-order Birch–Murnaghan is cubic in V^(-2/3). Require a sampled
    # interior well AND a positive-curvature stationary point within the grid.
    if np.argmin(energies) in (0, len(energies)-1):
        return None
    u = (volumes[3]/volumes)**(2/3)-1
    poly = np.polynomial.Polynomial.fit(u, energies-energies[3], 3)
    for root in poly.deriv().roots():
        if not np.isreal(root) or not u[-1] < root.real < u[0]:
            continue
        x = root.real
        curvature = poly.deriv(2)(x)
        if curvature > 0 and poly(x) < min(poly(u[0]), poly(u[-1])):
            v = volumes[3]/(1+x)**1.5
            return v, curvature*(2*(1+x)/3)**2/v/GPa
    return None


def rows(source, name, predictions):
    p = np.genfromtxt(predictions, delimiter=',', names=True)
    count = 7*len(ELEMENTS)*len(PHASES)
    if (p.dtype.names != FIELDS or p.shape != (count,) or not np.array_equal(p['frame'], np.arange(count))
            or not all(np.isfinite(p[key]).all() for key in FIELDS)):
        raise ValueError(f'{name}: incomplete or nonfinite predictions')
    digest = sha256(predictions)
    for j, (element, phase, n, v, e, pressure) in enumerate(reference(source)):
        a = p[7*j:7*j+7]
        if not (np.all(a['atoms'] == n) and np.all(a['Z'] == atomic_numbers[element]) and
                np.allclose(a['volume_A3'], v, atol=1e-8, rtol=1e-10)):
            raise ValueError(f'{name} {element} {phase}: frame mismatch')
        model = a['energy_eV']
        diff = 1000*((model-model[3])-(e-e[3]))/n
        dp = (a['pressure_eV_A3']-pressure)/GPa
        ref, fit = minimum(v, e), minimum(v, model)
        record = dict(model=name, element=element, phase=phase, volume_at_A3=v[3]/n,
                      ref_eV_at=e[3]/n, model_eV_at=model[3]/n,
                      curve_rmse_meV_at=np.sqrt(np.mean(np.delete(diff, 3)**2)),
                      pressure_rmse_GPa=np.sqrt(np.mean(dp**2)), pressure_bias_GPa=dp.mean(),
                      peak_F_rms_eV_A=a['force_rms_eV_A'].max(),
                      ref_interior=int(ref is not None), model_interior=int(fit is not None),
                      ref_v0_at_A3=ref[0]/n if ref else '', ref_B_GPa=ref[1] if ref else '',
                      model_v0_at_A3=fit[0]/n if fit else '', model_B_GPa=fit[1] if fit else '',
                      delta_v_pct='', delta_B_pct='', predictions_sha256=digest)
        if ref and fit:
            record['delta_v_pct'], record['delta_B_pct'] = (
                200*(b-a)/(a+b) for a,b in zip(ref,fit,strict=True))
        yield record


def score(source, output, files):
    result = []
    seen = set()
    for arg in files:
        name, path = arg.split('=', 1)
        if not name or name in seen:
            raise ValueError('each model needs a unique label')
        seen.add(name)
        records = list(rows(source, name, Path(path)))
        for i in range(0, len(records), 4):
            group = records[i:i+4]
            ref, pred = (np.array([r[f'{key}_eV_at'] for r in group]) for key in ('ref', 'model'))
            # Fixed central volumes, no extrapolated minima or per-phase offsets.
            for j, row in enumerate(group):
                row['reference_lowest'] = PHASES[ref.argmin()]
                row['predicted_lowest'] = PHASES[pred.argmin()]
                row['relative_error_meV_at'] = 1000*((pred[j]-pred[ref.argmin()])-(ref[j]-min(ref)))
        result.extend(records)
        paired = [r for r in records if r['ref_interior'] and r['model_interior']]
        v = [abs(r['delta_v_pct']) for r in paired]
        print(name, 'paired', len(v), '/', sum(r['ref_interior'] for r in records),
              'median |ΔV| %', np.median(v) if v else 'NA', 'lowest of four',
              sum(r['reference_lowest']==r['predicted_lowest'] for r in records[::4]), '/', len(ELEMENTS))
    with output.open('x', newline='') as out:
        w = csv.DictWriter(out, fieldnames=result[0], lineterminator='\n')
        w.writeheader()
        w.writerows(result)


def aggregate(phases, checkpoints, baselines, summary, paired):
    """Report all wells, not just successfully fitted ones; resample whole elements."""
    models = {}
    with phases.open(newline='') as f:
        for row in csv.DictReader(f):
            models.setdefault(row['model'], []).append(row)
    totals, groups = [], {}
    keys = [(e, p) for e in ELEMENTS for p in PHASES]
    ii, jj = np.triu_indices(len(PHASES), 1)
    for name, records in models.items():
        if [(r['element'], r['phase']) for r in records] != keys:
            raise ValueError(f'{name}: incomplete or reordered elemental curves')
        hashes = {r['predictions_sha256'] for r in records}
        if len(hashes) != 1:
            raise ValueError(f'{name}: inconsistent prediction identity')

        def matrix(key):
            return np.array([float(r[key]) if r[key] else np.nan for r in records]).reshape(
                len(ELEMENTS), len(PHASES))

        curve, pressure = matrix('curve_rmse_meV_at'), matrix('pressure_rmse_GPa')
        vol, bulk_err = abs(matrix('delta_v_pct')), abs(matrix('delta_B_pct'))
        ref, pred = matrix('ref_eV_at'), matrix('model_eV_at')
        if not (np.all(matrix('ref_interior') == 1) and np.isfinite([curve, pressure, ref, pred]).all()
                and np.array_equal(np.isfinite(vol), matrix('model_interior') == 1)
                and np.array_equal(np.isfinite(vol), np.isfinite(bulk_err))):
            raise ValueError(f'{name}: inconsistent fits or nonfinite observations')
        d, g = ref[:, ii]-ref[:, jj], pred[:, ii]-pred[:, jj]
        ordered = d*g > 0
        lowest = np.argmin(ref, 1) == np.argmin(pred, 1)
        totals.append(dict(
            model=name, interior=np.isfinite(vol).sum(),
            fitted_median_abs_volume_pct=np.nanmedian(vol) if np.isfinite(vol).any() else '',
            fitted_median_abs_bulk_pct=np.nanmedian(bulk_err) if np.isfinite(bulk_err).any() else '',
            within4pct_count=(vol <= 4).sum(), lowest=lowest.sum(), pair_order=ordered.sum(),
            pair_gt10_total=(abs(d) > .01).sum(), pair_gt10_correct=(ordered & (abs(d) > .01)).sum(),
            relative_phase_RMSE_meV_at=1000*np.sqrt(np.mean((d-g)**2)),
            curve_RMSE_meV_at=np.sqrt(np.mean(curve**2)), median_curve_RMSE_meV_at=np.median(curve),
            pressure_RMSE_GPa=np.sqrt(np.mean(pressure**2)), median_pressure_RMSE_GPa=np.median(pressure),
            mean_pressure_bias=matrix('pressure_bias_GPa').mean(),
            max_cubic_force_rms=matrix('peak_F_rms_eV_A').max(),
            checkpoint_sha256=checkpoints[name], prediction_sha256=hashes.pop(), acwf_sha256=DIGEST))
        groups[name] = dict(volume4=(vol <= 4).mean(axis=1), lowest=lowest.astype(float),
                            pair=ordered.mean(axis=1), pressure_MSE=(pressure**2).mean(axis=1),
                            curve_MSE=(curve**2).mean(axis=1), phase_MSE=(1.e6*(d-g)**2).mean(axis=1))
    if len(groups) < 2 or not baselines or not set(baselines) <= groups.keys():
        raise ValueError('need two models and a known baseline')
    n = len(ELEMENTS)
    idx = np.random.default_rng(20261217).integers(0, n, size=(10000, n))
    intervals = []
    for base in baselines:
        for name, group in groups.items():
            if name == base:
                continue
            for key, values in group.items():
                reference_values = groups[base][key]
                metric = np.sqrt if key.endswith('_MSE') else lambda a: a
                diff = metric(values[idx].mean(axis=1))-metric(reference_values[idx].mean(axis=1))
                lo, hi = np.percentile(diff, [2.5, 97.5])
                intervals.append(dict(model=name, baseline=base, metric=key.replace('_MSE', '_RMSE'),
                                      delta=metric(values.mean())-metric(reference_values.mean()), lo=lo, hi=hi))
    for path, data in ((summary, totals), (paired, intervals)):
        with path.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=data[0], lineterminator='\n')
            w.writeheader()
            w.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=SOURCE)
    p.add_argument('source', type=Path)
    modes = p.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'external', 'score'):
        q = modes.add_parser(mode)
        q.add_argument('output', type=Path)
        if mode == 'external':
            q.add_argument('model')
            q.add_argument('weights', type=Path)
        if mode == 'score':
            q.add_argument('files', nargs='+', metavar='MODEL=CSV')
    q = modes.add_parser('aggregate')
    q.add_argument('phases', type=Path)
    q.add_argument('summary', type=Path)
    q.add_argument('paired', type=Path)
    q.add_argument('--baseline', action='append', required=True)
    q.add_argument('--checkpoint', action='append', required=True, metavar='MODEL=WEIGHTS')
    a = p.parse_args()
    if a.mode == 'aggregate':
        require_hash(a.source, DIGEST)
        checkpoints = {}
        for spec in a.checkpoint:
            name, path = spec.split('=', 1)
            if name in checkpoints:
                p.error(f'duplicate checkpoint: {name}')
            checkpoints[name] = sha256(Path(path))
        aggregate(a.phases, checkpoints, a.baseline, a.summary, a.paired)
    elif a.mode == 'prepare':
        prepare(a.source, a.output)
    elif a.mode == 'external':
        external(a.source, a.model, a.weights, a.output)
    else:
        score(a.source, a.output, a.files)


if __name__ == '__main__':
    main()
