#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Compare released potentials on native Loup-F trajectories, not against DFT.

Every path has its own energy zero. Use matching frames and the same reference
calculator throughout a path. Unwrapped displacement is from the initial frame.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from ase.io import iread
from benchmark_external_models import load, sha256


def replay(path, calc, metadata, steps):
    digest = sha256(path)
    frames = iter(iread(path, format='extxyz', index=':'))
    start = None
    remaining = set(steps)
    last_step = -1
    for atoms in frames:
        info = atoms.info
        step = info['step']
        if not isinstance(step, (int, np.integer)) or step <= last_step or (start is None and step != 0):
            raise ValueError(f'{path}: expected increasing integer steps from zero')
        last_step = step
        if not atoms.pbc.all() or not np.isfinite(atoms.positions).all():
            raise ValueError(f'{path}: invalid periodic frame at {step}')
        if start is not None and (not np.array_equal(start.numbers, atoms.numbers)
                                  or not np.array_equal(start.cell, atoms.cell)):
            raise ValueError(f'{path}: atom order or cell changed at {step}')
        if step not in remaining:
            continue
        remaining.remove(step)
        energy = float(info['pred_PE_eV'])
        forces = atoms.arrays['pred_force']
        atoms.calc = calc
        other = atoms.get_potential_energy()
        other_forces = atoms.get_forces()
        if not (np.isfinite(energy) and np.isfinite(other) and other_forces.shape == forces.shape == (len(atoms), 3)
                and np.isfinite(forces).all() and np.isfinite(other_forces).all()):
            raise ValueError(f'{path}: invalid predictions at {step}')
        if start is None:
            start = atoms
            energy0, other0 = energy, other
        yield {
            'path': path.stem, 'release': metadata['model'], 'step': step, 'time_fs': info['time_fs'],
            'atoms': len(atoms), 'MSD_A2': np.sum((atoms.positions - start.positions)**2) / len(atoms),
            'native_delta_eV_at': (energy - energy0) / len(atoms),
            'release_delta_eV_at': (other - other0) / len(atoms),
            'force_difference_rms_eV_A': np.sqrt(np.mean((forces - other_forces)**2)),
            'native_force_rms_eV_A': np.sqrt(np.mean(forces**2)),
            'release_force_rms_eV_A': np.sqrt(np.mean(other_forces**2)),
            'trajectory_sha256': digest, 'release_sha256': metadata['ckpt_sha256'],
        }
    if remaining:
        raise ValueError(f'{path}: missing steps {sorted(remaining)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--steps', nargs='+', type=int, required=True, help='report steps; zero is always included')
    args = parser.parse_args()
    if len({p.stem for p in args.paths}) != len(args.paths):
        parser.error('trajectory stems must be distinct')
    if not any(step > 0 for step in args.steps) or min(args.steps) < 0:
        parser.error('supply at least one positive step and no negative steps')
    calc, metadata = load(args.model, args.weights, fetch=False)
    requested = {0, *args.steps}
    rows = [r for p in args.paths for r in replay(p, calc, metadata, requested)]
    with args.output.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
