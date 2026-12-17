#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched 40-atom OAM controls using ILMlip's compiled FP64 CPU calculator.

Run from an empty output directory with CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=1
and OPENBLAS_NUM_THREADS=1. First use harmonic.py --save-start start.npz with
the same xyz and the desired velocity seeds. --models contains OAM-*-omat.pt.

python harmonic_external.py --start start.npz --xyz sto-40.xyz --models models --workers 12

Each .npy trajectory contains PE (eV), KE (eV), min distance (A) and MSD (A^2)
for steps 0..10000, in that order. The force stencils follow harmonic.py layout.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np


import harmonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'loup_f_gate1'))
from benchmark_external_models import OAM, require_hash
from compare_forces import properties


def starts(path, xyz):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].item())
        if archive['xyz_sha256'].item() != meta['xyz_sha256']:
            raise ValueError('inconsistent geometry digest')
        require_hash(xyz, meta['xyz_sha256'])
        m, v = archive['masses'], archive['velocities']
        seeds = archive['seeds'].tolist()
        if (m.shape != (meta['N'],) or v.shape != (len(seeds), 3*meta['N']) or
                not seeds or len(set(seeds)) != len(seeds) or
                not np.isfinite(m).all() or not (m > 0).all() or not np.isfinite(v).all()):
            raise ValueError('invalid native initial conditions')
        if (archive['mass_sha256'].item() != hashlib.sha256(m).hexdigest() or
                archive['velocity_sha256'].tolist() != [hashlib.sha256(row).hexdigest() for row in v]):
            raise ValueError('native start digest mismatch')
    info = {k: meta[k] for k in ('N', 'fs', 'kb', 'fine_A', 'temp_K', 'frame', 'xyz_sha256')}
    return m, v, seeds, info


def stencil(calc, atoms, label, meta):
    x = atoms.positions
    calc.calculate(atoms)
    center = calc.results['forces'].ravel()
    fixed = calc._nl
    edge_counts = {int(calc.n_edges)}
    tape = np.empty((2, 2*x.size+1, x.size))
    for block, step in zip(tape, (2*meta['fine_A'], meta['fine_A'])):
        for k in range(x.size):
            old = x.flat[k]
            for i, dx in enumerate((step, -step)):
                x.flat[k] = old + dx
                calc.calculate(atoms)
                edge_counts.add(int(calc.n_edges))
                block[2*k+i] = calc.results['forces'].ravel()
            x.flat[k] = old
        calc.calculate(atoms)
        block[-1] = calc.results['forces'].ravel()
    if calc._nl is not fixed or calc.n_rebuilds != 1 or not np.array_equal(center, tape[1, -1]):
        raise ValueError('stencil did not retain the initial Verlet list and identical center force')
    np.save(f'{label}-forces.npy', tape)
    meta.update(force_tape_sha256=hashlib.sha256(tape).hexdigest(),
                center_force_sha256=hashlib.sha256(center).hexdigest(),
                fixed_candidate_edges=len(fixed['args'][2]), active_edge_counts=sorted(edge_counts))
    return list(harmonic.records(meta, mass, ref, velocities, tape, SEEDS, False))


def nonlinear(calc, atoms, label, seed, meta):
    n, dt, steps = len(atoms), meta['fs'], harmonic.STEPS
    initial = velocities[SEEDS.index(seed)]
    v = initial.reshape(n, 3).copy()
    x = atoms.positions
    origin = x.copy()
    half = 0.5*dt/mass[:, None]
    cell = atoms.cell.array
    inv = np.linalg.inv(cell)
    i, j = np.triu_indices(n, k=1)
    trajectory = np.empty((steps+1, 4))
    calc.calculate(atoms)
    force = calc.results['forces']
    initial_force_hash = hashlib.sha256(force).hexdigest()
    for step in range(steps+1):
        if step:
            v += half*force
            x += dt*v
            calc.calculate(atoms)
            force = calc.results['forces']
            v += half*force
        ke = 0.5*np.sum(mass[:, None]*v*v)
        frac = (x[i]-x[j]) @ inv
        disp = (frac - np.rint(frac)) @ cell
        rmin = np.sqrt(np.einsum('ij,ij->i', disp, disp).min())
        trajectory[step] = calc.results['energy'], ke, rmin, np.sum((x-origin)**2)/n
    pe, ke, rmin, msd = trajectory.T
    # Any image not considered by fractional wrapping has at least half the
    # smallest perpendicular cell height as a lower bound on its distance.
    if not np.isfinite(trajectory).all() or rmin.min() <= 1e-6 or rmin.max() >= 0.5/np.linalg.norm(inv, axis=0).max():
        raise ValueError('nonfinite state, coincidence or ambiguous closest periodic image')
    total = pe+ke
    de = (total-total[0])*1000/n
    fit = 12*((np.arange(steps+1) @ de)-steps*0.5*de.sum())/((steps+1)*(steps+2))
    peak = int(np.abs(de).argmax())
    np.save(f'{label}-{seed}.npy', trajectory)
    return dict(meta, velocity_seed=seed, velocity_sha256=hashlib.sha256(initial).hexdigest(),
                center_force_sha256=initial_force_hash, dt_fs=1, steps=steps,
                integrator='verlet', peak_step=peak, max_abs_meV_at=abs(de[peak]),
                signed_peak_meV_at=de[peak], final_meV_at=de[-1], fitted_meV_at=fit,
                fitted_meV_at_ps=fit*1000/steps, closest_A=rmin.min(), final_MSD_A2=msd[-1],
                final_K=2*ke[-1]/((3*n-3)*meta['kb']), rebuilds=calc.n_rebuilds,
                trajectory_sha256=hashlib.sha256(trajectory).hexdigest())


def run(job):
    label, seed = job
    calc = cpu.CpuCalculator(options.models/f'{label}.pt', dtype='float64', n_threads=1,
                             compute_stress=False, skin=0.5, async_rebuild=False)
    if calc.model.dtype != np.float64 or calc.engine != 'cpp':
        raise ValueError('expected C++ FP64 engine')
    meta = dict(common, model=label, ckpt_sha256=OAM[label], rc_A=calc.rcut,
                skin_A=calc.skin, precision='float64', library_sha256=harmonic.digest(cpu.library()))
    if seed is None:
        rows = stencil(calc, structure.copy(), label, meta)
        path = Path(f'{label}-harmonic.jsonl')
    else:
        rows = [nonlinear(calc, structure.copy(), label, seed, meta)]
        path = Path(f'{label}-{seed}.jsonl')
    path.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))
    return rows


def summary(results):
    for name in OAM:
        for record in results[name, None]:
            vv, = results[name, record['velocity_seed']]
            if any(vv[k] != record[k] for k in ('velocity_sha256', 'center_force_sha256')):
                raise ValueError(f'{name}: unmatched nonlinear and harmonic starts')
            row = {k: vv[k] for k in ('model', 'velocity_seed', 'max_abs_meV_at', 'peak_step',
                                       'final_meV_at', 'fitted_meV_at_ps', 'closest_A', 'final_K', 'final_MSD_A2')}
            row.update({k: record.get(k) for k in ('max_THz', 'negative_modes',
                                                   'force_projection_onto_labels', 'force_label_rmse_eV_A')})
            positive = record.get('positive_modes_only_diagnostic_no_rescale', {})
            row.update(positive_only_diagnostic_meV_at=positive.get('max_abs_meV_at'),
                       full_quadratic_meV_at=record['full']['max_abs_meV_at'])
            row.update({k: vv[k] for k in ('ckpt_sha256', 'velocity_sha256', 'xyz_sha256',
                                            'library_sha256', 'trajectory_sha256')})
            row['force_tape_sha256'] = record['force_tape_sha256']
            yield row


if __name__ == '__main__':
    if any(os.getenv(k) != v for k, v in [('CUDA_VISIBLE_DEVICES', ''), ('OMP_NUM_THREADS', '1'),
                                          ('OPENBLAS_NUM_THREADS', '1')]):
        raise SystemExit('CPU only; disable CUDA and set both thread counts to 1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', required=True, type=Path)
    parser.add_argument('--xyz', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    options = parser.parse_args()
    from ase.io import read
    from ilmlip import cpu

    mass, velocities, SEEDS, common = starts(options.start, options.xyz)
    structure = read(options.xyz, format='extxyz', index=common['frame'], properties_parser=properties)
    if len(structure) != len(mass) or not structure.pbc.all():
        raise ValueError('incompatible geometry or boundary conditions')
    ref = None
    if structure.calc is not None and 'forces' in structure.calc.results:
        ref = structure.get_forces().ravel()
    structure.calc = None
    for label, digest in OAM.items():
        require_hash(options.models/f'{label}.pt', digest)
    common.update(engine='ilmlip.cpu.CpuCalculator', start_sha256=harmonic.digest(options.start),
                  packages={k: importlib.metadata.version(k) for k in ('ilmlip','numpy','ase','vesin')})
    jobs = [(name, seed) for seed in (*SEEDS, None) for name in OAM]
    with multiprocessing.get_context('fork').Pool(options.workers) as pool:
        results = dict(zip(jobs, pool.map(run, jobs), strict=True))
    rows = list(summary(results))
    with open('results.csv', 'x', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
