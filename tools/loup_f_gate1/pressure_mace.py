#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Native MACE-MatPES PBE pressure reference. No refits, D3 or extra core.

Use the exact expanded default-head LOUPC001 exports in pressure_dev_mace.json.
Reference: https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0
"""

import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from ase.io import iread
from loupmd import _core, models
from pressure_dev import require_file
from pressure_score import FRAMES, XYZ

SOURCE = 'e618ad582b84239905b9c3b77ce6e9ce111b0ecd1533223a1a6aac7a696b8aa0'


def run(panel, manifest, bundle, out):
    pins = json.loads(manifest.read_text())
    if pins['model'] != SOURCE or models.find('matpes-pbe', head='default').checkpoint.sha256 != SOURCE:
        raise ValueError('wrong source checkpoint')
    frames = list(iread(require_file(panel/'pressure.xyz', XYZ), format='extxyz'))
    with require_file(panel/'frames.csv', FRAMES).open() as f:
        owners = [int(r['cohort']) for r in csv.DictReader(f)]
    if len(owners) != len(frames) or set(map(int, pins['bundles'])) != set(owners):
        raise ValueError('incomplete cohort coverage')
    predictions = [None]*len(frames)
    for cohort in dict.fromkeys(owners):
        # One expanded file at a time; the direct engine also accepts an
        # anonymous Linux file without resolving /proc/self/fd to its label.
        with bundle(cohort) as path:
            require_file(Path(path), pins['bundles'][str(cohort)])
            engine = _core.LoupEngine(str(path), device_id=0)
            system = None
            for i, a in enumerate(frames):
                if owners[i] != cohort:
                    continue
                if system != tuple(a.numbers):
                    engine.set_system(a.numbers, a.get_masses(), skin=.5)
                    system = tuple(a.numbers)
                e, f, s = engine.evaluate(a.positions, a.cell.array, compute_stress=True)
                if not (np.isfinite(e) and np.isfinite(f).all() and np.isfinite(s).all()):
                    raise ValueError(f'nonfinite frame {i}')
                predictions[i] = e, f, -np.trace(s)/3
            del engine
    out.mkdir()
    with (out/'mace.csv').open('x') as table, (out/'mace-forces.csv').open('x') as rows:
        table.write('frame,atoms,Z,volume_A3,energy_eV,pressure_eV_A3,force_rms_eV_A\n')
        rows.write(f'# ckpt_sha256={SOURCE}\nframe,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz\n')
        prop = csv.writer(table, lineterminator='\n')
        forces = csv.writer(rows, lineterminator='\n')
        for i, (atoms, (e, f, p)) in enumerate(zip(frames, predictions, strict=True)):
            prop.writerow((i, len(atoms), 0, atoms.get_volume(), e, p, np.sqrt(np.mean(f**2))))
            for k, (z, ref, obs) in enumerate(zip(atoms.numbers, atoms.get_forces(), f, strict=True)):
                forces.writerow((i, k, z, *ref, *obs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('panel', 'manifest', 'bundles', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()

    @contextmanager
    def expanded(index):
        yield args.bundles/f'mace-matpes-pbe_c{index:02}.loup'

    run(args.panel, args.manifest, expanded, args.out)
