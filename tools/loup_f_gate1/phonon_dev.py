#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Finite-displacement DEV diagnostic, not a held-out structure split.

Fetch each https://mdr.nims.go.jp/filesets/{fileset}.md below as MPID.md.
Source: Atsushi Togo, NIMS MDR phonon calculation database (CC BY 4.0).
Changes: parse the Fulltext transcription, regenerate displaced geometries,
compare signed spectra at commensurate q only, no Born-charge correction.
Phonopy method: https://doi.org/10.1088/1361-648X/acd831 . Use phonopy 2.48.0.

prepare INPUT PANEL; eval PANEL OUTPUT MD CHECKPOINT HEAD (one GPU job);
external PANEL OUTPUT WEIGHTS MODEL (pinned benchmark_external.py CPU env);
score INPUT OUTPUT.csv label=OUTPUT ... (CPU). Only eval needs CUDA; eval
requires just Python's standard library. The panel contains no training files.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

# MP number: (fileset UUID, whitespace/markdown-escape independent SHA256 of
# the complete phonopy payload following 'phonopy:', displacements, atoms).
SOURCES = {
    149: ('d7366223-c1b4-4047-aca3-bb65855dfdbb',
          'dcac163daab61c07c0838ac97facfe70c558e44247c15bad1119a415f57238f2', 1, 64),
    5229: ('1b2a9479-a6f1-4749-beb3-a8e30d9fad04',
           '150aac8a3ce13fc18d305555024247be9acff012677c354fe07c7a23e94dea73', 4, 135),
    639741: ('687b0f7e-acb4-43c8-982c-f167a02e17f3',
             '1e8ba2b93d755909a866db4153064a3e3924e12a8902422fd48aa03808a9ab11', 12, 144),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crystal(directory, mp):
    import numpy as np
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    uid, fingerprint, nd, n = SOURCES[mp]
    text = (directory / f'{mp}.md').read_text(encoding='utf-8').replace('\\', '')
    text = text.partition('phonopy:')[2]
    if hashlib.sha256(''.join(text.split()).encode()).hexdigest() != fingerprint:
        raise ValueError(f'wrong or incomplete MDR Fulltext for mp-{mp}, {uid}')

    def vectors(block):
        return np.array([s.split(',') for s in re.findall(r'\[([^]]+)\]', block)], float)

    def atoms(name):
        section = text.split(name + ':', 1)[1]
        entries = re.findall(r'symbol:\s*(\w+)\s*#\s*\d+\s+coordinates:\s*(\[[^]]+\])\s+mass:\s*([\d.]+)',
                             section.split('points:', 1)[1].split('lattice:', 1)[0])
        symbols, xyz, mass = zip(*entries)
        return PhonopyAtoms(symbols=list(symbols), cell=vectors(section.split('points:')[0]),
                            scaled_positions=vectors(''.join(xyz)), masses=np.array(mass, float))

    # The MDR transcription flattens YAML newlines, including comments. Do not
    # pass it to a YAML reader. Cross-check all supercell indices independently.
    unit = atoms('unit_cell')
    reference = atoms('supercell')
    primitive = vectors(text.split('primitive_matrix:')[1].split('supercell_matrix:')[0]) \
        if 'primitive_matrix:' in text else np.eye(3)
    matrix = vectors(text.split('supercell_matrix:')[1].split('primitive_cell:')[0]).astype(int)
    ph = Phonopy(unit, matrix, primitive_matrix=primitive)
    sc = ph.supercell
    delta = sc.scaled_positions - reference.scaled_positions
    if (len(sc) != n or sc.symbols != reference.symbols or not np.allclose(sc.cell, reference.cell)
            or np.abs(delta - np.rint(delta)).max() > 1e-8):
        raise ValueError(f'mp-{mp}: supercell order differs from MDR')
    records = []
    for block in text.split('displacements:')[1].split('- atom:')[1:]:
        index, rest = block.split('displacement:')
        displacement, force = rest.split('forces:')
        records.append({'number': int(index) - 1, 'displacement': vectors(displacement)[0], 'forces': vectors(force)})
    forces = np.array([r['forces'] for r in records])
    if (forces.shape != (nd, n, 3) or not np.isfinite(forces).all()
            or not all(0 <= r['number'] < n and abs(np.linalg.norm(r['displacement']) - .01) < 1e-10
                       for r in records)):
        raise ValueError(f'mp-{mp}: invalid displacements or forces')
    ph.dataset = {'natom': n, 'first_atoms': records}
    return ph, forces


def xyz(atoms):
    def row(v):
        return ' '.join(format(x, '.16g') for x in v)
    return (f'{len(atoms)}\nLattice="{row(atoms.cell.ravel())}" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            + ''.join(f'{sym} {row(pos)}\n' for sym, pos in zip(atoms.symbols, atoms.positions)))


def panel(ph):
    return xyz(ph.supercell) + ''.join(map(xyz, ph.supercells_with_displacements))


def prepare(args):
    args.panel.mkdir()
    for mp in SOURCES:
        ph, _ = crystal(args.source, mp)
        (args.panel / f'{mp}.xyz').write_bytes(panel(ph).encode())


def evaluate(args):
    args.output.mkdir()
    metadata = {'binary': digest(args.md), 'ckpt': digest(args.ckpt), 'head': args.head}
    for mp, (_, _, nd, _) in SOURCES.items():
        path = args.panel / f'{mp}.xyz'
        metadata[str(mp)] = digest(path)
        with (args.output / f'{mp}.log').open('xb') as f:
            for i in range(nd + 1):
                subprocess.run([args.md, '--mode', 'eval', '--xyz', path, '--frame', str(i),
                                '--head', args.head, '--ckpt', args.ckpt], stdout=f, check=True)
    if digest(args.ckpt) != metadata['ckpt'] or digest(args.md) != metadata['binary']:
        raise ValueError('binary or checkpoint changed during evaluation')
    (args.output / 'inputs.json').write_text(json.dumps(metadata, indent=2) + '\n')


def external(args):
    from ase.io import iread

    from benchmark_external import calculate
    from benchmark_external_models import load

    calc, info = load(args.model, args.weights, fetch=False)
    args.output.mkdir()
    metadata = {'binary': info.get('library_sha256', ''), 'ckpt': info['ckpt_sha256'],
                'head': info['head'], 'release': info}
    for mp, (_, _, nd, _) in SOURCES.items():
        path = args.panel / f'{mp}.xyz'
        metadata[str(mp)] = digest(path)
        count = 0
        with (args.output / f'{mp}.log').open('x') as out:
            for atoms in iread(path, index=':'):
                _, forces, _, _ = calculate(calc, atoms)
                for i, vector in enumerate(forces):
                    print('force_eV_A', i, atoms[i].symbol, *map(float, vector), file=out)
                count += 1
        if count != nd + 1:
            raise ValueError(f'wrong frame count for mp-{mp}')
    (args.output / 'inputs.json').write_text(json.dumps(metadata, indent=2) + '\n')


def spectrum(ph, forces):
    import numpy as np
    from phonopy.harmonic.dynmat_to_fc import get_commensurate_points

    ph.produce_force_constants(forces=forces, fc_calculator='traditional', show_drift=False)
    ph.symmetrize_force_constants(level=2, show_drift=False)
    matrix = np.rint(ph.supercell.cell @ np.linalg.inv(ph.primitive.cell)).astype(int)
    q = get_commensurate_points(matrix.T)
    ph.run_qpoints(q)
    freq = ph.qpoints.frequencies
    if freq.size != 3 * len(ph.supercell) or not np.isfinite(freq).all():
        raise ValueError('incomplete commensurate spectrum')
    return freq.copy()


def prediction(directory, mp, ph, meta):
    import numpy as np

    if meta[str(mp)] != hashlib.sha256(panel(ph).encode()).hexdigest():
        raise ValueError(f'{directory}: changed mp-{mp} geometry')
    text = (directory / f'{mp}.log').read_text()
    rows = [s.split() for s in text.splitlines() if s.startswith('force_eV_A ')]
    symbols = ph.supercell.symbols
    n = len(symbols)
    if len(rows) != n * (SOURCES[mp][2] + 1) or any(
            len(row) != 6 or int(row[1]) != j % n or row[2] != symbols[j % n] for j, row in enumerate(rows)):
        raise ValueError(f'{directory}: missing or misordered forces for mp-{mp}')
    f = np.array([r[3:] for r in rows], float).reshape(-1, n, 3)
    if not np.isfinite(f).all():
        raise ValueError('nonfinite forces')
    # The DFT geometry need not be stationary on the model PES. Subtract its
    # model force, not the force at a model-relaxed (different) geometry.
    return f[1:] - f[0], float(np.max(np.linalg.norm(f[0], axis=1)))


def score(args):
    import numpy as np

    records = []
    for mp in SOURCES:
        ph, f = crystal(args.source, mp)
        ref = spectrum(ph, f)
        for name_path in args.predictions:
            name, path = name_path.split('=', 1)
            directory = Path(path)
            meta = json.loads((directory / 'inputs.json').read_text())
            pred, f0 = prediction(directory, mp, ph, meta)
            freq = spectrum(ph, pred)
            err = freq - ref  # ordered eigenfrequencies within each q, not branch tracking
            records.append({
                'model': name, 'head': meta['head'], 'mp_id': mp, 'q': len(ref), 'modes': ref.size,
                'force0_max_eV_A': f0, 'displacement_force_rel': np.linalg.norm(pred-f) / np.linalg.norm(f),
                'mae_THz': np.mean(abs(err)), 'rmse_THz': np.sqrt(np.mean(err**2)),
                'bias_THz': np.mean(err), 'max_error_THz': np.max(abs(err)),
                'dft_min_THz': ref.min(), 'min_THz': freq.min(), 'dft_max_THz': ref.max(), 'max_THz': freq.max(),
                'dft_below_neg05': int((ref < -.5).sum()), 'below_neg05': int((freq < -.5).sum()),
                'dft_sha256': SOURCES[mp][1], 'model_sha256': meta['ckpt'], 'binary_sha256': meta['binary'],
                'geometry_sha256': meta[str(mp)], 'log_sha256': digest(directory / f'{mp}.log'),
            })
    with args.output.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    for cmd, fn, paths in [('prepare', prepare, ('source', 'panel')),
                           ('eval', evaluate, ('panel', 'output', 'md', 'ckpt')),
                           ('external', external, ('panel', 'output', 'weights')),
                           ('score', score, ('source', 'output'))]:
        parser = sub.add_parser(cmd)
        parser.set_defaults(run=fn)
        for path in paths:
            parser.add_argument(path, type=Path)
        if cmd == 'eval':
            parser.add_argument('head')
        if cmd == 'external':
            parser.add_argument('model')
        if cmd == 'score':
            parser.add_argument('predictions', nargs='+')
    args = cli.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
