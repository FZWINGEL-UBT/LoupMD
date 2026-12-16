#!/usr/bin/env python3
"""Reproduce the two sealed 2,048-frame challenges and nested MatPES 262,144 train.

Offline CPU only. For the pinned files use Python 3.12, numpy 2.5.5, ase 3.30.0,
pyarrow 26.0.1 and lmdb 3.0.0 (wrapping depends on floating-point math).
First reproduce the
128k files as in docs/loup_f/PRETRAINING_128K.md, keeping both raw caches:

  python3 prepare_frontier.py --matpes128k DATA/matpes128k \
      --omat24-128k DATA/omat24_128k --raw-dir MATPES_PARQUET_DIR \
      --omat-raw-dir ORIGINAL_4096/omat24/raw --outdir NEW_DIRECTORY

For the independent follow-up, add --reserve-from ORIGINAL_OUTDIR and use a
new --outdir. This excludes the original panels and the 262k expansion before
selecting all 364 remaining MatPES and the next 4,096 OMat24 unseen formulas.

The challenges are evaluation-only, NOT validation for model/checkpoint choice.
Use the original valid512.xyz for training. No published test split is read.
All coordinates are wrapped Cartesian Å; E is total eV, F is eV/Å, and stress
is ASE-sign eV/Å³ (xx yy zz yz xz xy). No fitted offsets or teacher labels.

Kaplan et al., MatPES, https://arxiv.org/abs/2503.04070 (PBE v2025.3,
BSD-3-Clause). Barroso-Luque et al., OMat24, https://arxiv.org/abs/2410.12771
§§2.2, 2.4 (CC BY 4.0); corrected 241220 rattled-subsample validation only.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import pyarrow.parquet as pq
from ase.data import atomic_numbers, chemical_symbols
from ase.stress import voigt_6_to_full_3x3_stress

import prepare_omat24 as omat
import prepare_scale_data as matpes


N_EVAL = 2048
N_EXTRA = 131072
PARQUET = {
    'train': '91b2c484f3b5bb21701a9d0ffc7015bd622e80640a5ce54c7864f5b67d3685ac',
    'validation': 'b07ba9e0701a47b70398c9425b476b53bdd5bf1f76d76a83be8e904ffd20a436',
}
BASE = {
    'train131072.xyz': '4611e13b279f514f307fc66ab2dd81994e472aac4480a9a50c31c2f159b1dc83',
    'valid512.xyz': '07909f99c012562e47584e18857595dc366fbfcef75d4a69e49bb97882f917c2',
    'train.xyz': '5fcf667e5c0fc498fa4692ec82455e90a408786b025028d175e820605597dca4',
    'validation.xyz': '66404231232ca6c130a4592bf322c2369ca2c9d5e9f1da52b88f51263ff474a4',
}
OUTPUT = {
    'matpes_challenge.xyz': 'd64e301191c07eb88bff87b17948235bf2fbdc4f9409c985428a2bbc389c23dc',
    'omat24_challenge.xyz': '41027355b82204fc9fd9317cbd1512d48df3cc89c14dedf9f4edb50ca0d1b98b',
    'train262144.xyz': '0d600dac0f92ddbc838b9bb60f551cf7921016867eb4cb89ea43ac8fb3b7e576',
}
# Zero-based PBE rows used in Gate 1: the 32+16 DFT pilot and the next
# 16+6 TRAIN geometries used by prepare_matpes_teacher.py. Exclude parents
# as well as IDs without needing any teacher checkpoint or teacher labels.
PILOT = {
    'train': [1603, 6755, 8718, 10574, 11116, 11131, 11421, 12013, 12019, 12874,
              15493, 15566, 16711, 17303, 18753, 18829, 18875, 19947, 22246, 23662,
              24130, 24796, 24871, 25417, 26012, 26996, 29767, 30924, 31658, 32307,
              33680, 35711, 36670, 37827, 38336, 40389, 41261, 42154, 42363, 42545,
              44813, 45933, 46389, 48450, 48806, 48818, 48957, 52802, 52947, 54275,
              54392, 56989, 57220, 57832],
    'validation': [915, 1454, 2086, 2335, 3774, 4108, 4593, 5242, 5604, 5629,
                   6330, 8146, 8982, 12728, 13379, 14022],
}


def require_hash(path, expected):
    actual = omat.sha256(path)
    if actual != expected:
        raise ValueError(f'{path}: expected SHA256 {expected}, got {actual}')


def formula(species):
    counts = Counter(species)
    divisor = math.gcd(*counts.values())
    return tuple(sorted((s, n // divisor) for s, n in counts.items()))


def geometry_keys(species, positions, cell):
    """Same lattice, modulo wrapping and atom order. Not a symmetry match."""
    frac = positions @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    prefix = np.rint(cell * 10000).astype('<i8').tobytes()
    z = [atomic_numbers[s] for s in species]

    def key(q):
        rows = np.column_stack((z, q))
        rows = rows[np.lexsort(rows[:, ::-1].T)]
        return hashlib.sha256(prefix + rows.astype('<i8', copy=False).tobytes()).digest()

    # Quantize before sorting; fold the fractional upper boundary back to zero.
    return (key(np.rint((frac @ cell) * 10000).astype('<i8')),
            key(np.rint(frac * 10000).astype('<i8') % 10000))


class Exclusions:
    def __init__(self):
        self.ids = set()
        self.mp = set()
        self.agm = set()
        self.formulas = set()
        self.cartesian = set()
        self.fractional = set()
        # The extension can revisit training parents and formulas, not held-out ones.
        self.held_mp = set()
        self.held_formulas = set()

    def add_geometry(self, species, positions, cell):
        cart, frac = geometry_keys(species, positions, cell)
        if cart in self.cartesian or frac in self.fractional:
            raise ValueError('Duplicate wrapped 4-decimal geometry')
        self.cartesian.add(cart)
        self.fractional.add(frac)

    def read_base(self, path, *, validation, omat24, prefix=None):
        require_hash(path, BASE[path.name] if path.name in BASE else OUTPUT[path.name])
        vocab = set()
        with path.open(encoding='ascii') as f:
            # The pinned 262k file begins with the entire pinned 128k file.
            if prefix:
                f.seek(prefix.stat().st_size)
            while line := f.readline():
                header = next(f)
                cell = np.fromstring(re.search(r'Lattice="([^"]+)"', header)[1], sep=' ').reshape(3, 3)
                atoms = [next(f).split(None, 4) for _ in range(int(line))]
                species = [a[0] for a in atoms]
                vocab.update(species)
                self.add_geometry(species, np.array([a[1:4] for a in atoms], float), cell)
                comp = formula(species)
                self.formulas.add(comp)
                if validation:
                    self.held_formulas.add(comp)
                if omat24:
                    self.agm.add(re.search(r'\bsid=(agm[0-9]+)_', header)[1])
                else:
                    self.ids.add(re.search(r'\bmatpes_id=(\S+)', header)[1])
                    mp = re.search(r'\bmp_id=(\S+)', header)[1]
                    self.mp.add(mp)
                    if validation:
                        self.held_mp.add(mp)
        return vocab

    def exclude_pilot(self, parquet, split):
        cols = ['matpes_id', 'mp_id', 'species', 'chemsys']
        pilot = parquet.read(columns=cols).take(PILOT[split]).to_pylist()
        for i, row in enumerate(pilot):
            if row['chemsys'] != 'O-Ti':
                raise ValueError('Wrong MatPES pilot source')
            comp = formula(row['species'])
            self.formulas.add(comp)
            # Teacher valid6 was sampled from native train (after DFT32 and
            # teacher train16). Its formulas are development data too.
            if split == 'validation' or i >= 32 + 16:
                self.held_formulas.add(comp)
            self.ids.add(row['matpes_id'])
            self.mp.add(row['mp_id'])
            self.held_mp.add(row['mp_id'])

    def hold_out(self, species, positions, cell, common):
        if not (2 <= len(species) <= 32 and set(species) <= common):
            return False
        comp = formula(species)
        if comp in self.formulas:
            return False
        self.add_geometry(species, positions, cell)
        self.formulas.add(comp)
        self.held_formulas.add(comp)
        return True


def matpes_challenge(parquet, seen, common):
    rows = parquet.read(columns=matpes.COLS).to_pylist()

    def order(i):
        return hashlib.sha256(b'loup-f-v4-chem-eval-v1:' + rows[i]['matpes_id'].encode()).digest()

    for i in sorted(range(len(rows)), key=order):
        r = rows[i]
        mp, mid, species = r['mp_id'], r['matpes_id'], r['species']
        if (not mp or mp in seen.mp or mid in seen.ids or r['functional'] != 'PBE' or not all(r['pbc'])
                or not 2 <= len(species) <= 32):
            continue
        cell = np.asarray(r['lattice']).reshape(3, 3)
        if abs(np.linalg.det(cell)) < 2 * len(species) or np.linalg.norm(np.linalg.inv(cell), axis=0).max() > 1:
            continue
        pos = matpes.wrap_positions(r['positions'], r['lattice'])
        if matpes.ase_min_distance(species, pos, r['lattice']) < 0.7:
            continue
        if not seen.hold_out(species, pos, cell, common):
            continue
        seen.mp.add(mp)
        seen.held_mp.add(mp)
        seen.ids.add(mid)
        r['positions'] = pos.tolist()
        yield str(i), matpes.row_to_extxyz(r, 'challenge')


def omat_challenge(sources, seen, common, count=N_EVAL):
    # Reuse the pinned selector's LMDB key ordering, not its label-tail filters.
    with ExitStack() as stack:
        streams = list(omat.candidates(sources, 'val', stack))
        calc_ids = {path.name: src['calc_id'] for path, src in sources.items()}
        for i in range(count):
            name, txn, keys = streams[i % len(streams)]
            for k in keys:
                r = json.loads(zlib.decompress(txn.get(k)))
                data = r['data']
                sid = data['sid']
                parent = data['parent_id'].split('_', 1)[0]
                if (data['task_type'] != 'Static' or not re.fullmatch('agm[0-9]+', parent)
                        or not sid.startswith(parent + '_') or data['calc_id'] != calc_ids[name]):
                    raise ValueError(f'Unexpected OMat24 source {name}:{k}')
                n = len(r['numbers'])
                if parent in seen.agm or not 2 <= n <= 32 or not all(r['pbc']):
                    continue
                cell, pos = np.asarray(r['cell']), np.asarray(r['positions'])
                inv = np.linalg.inv(cell)
                vol = abs(np.linalg.det(cell))
                if not 3 <= vol / n <= 120 or np.linalg.norm(inv, axis=0).max() > 1:
                    continue
                species = [chemical_symbols[z] for z in r['numbers']]
                if omat.geometry(np.asarray(r['numbers']), pos, cell, vol)[1] < 0.75:
                    continue
                wrapped = (pos @ inv % 1) @ cell
                if not seen.hold_out(species, wrapped, cell, common):
                    continue
                seen.agm.add(parent)
                # Raw ASE energy, NOT energy_corrected_mp2020. No pressure sign flip.
                stress = voigt_6_to_full_3x3_stress(r['stress'])
                lines = [str(n), f'Lattice="{omat.numbers(cell.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
                         f'energy={r["energy"]!r} stress="{omat.numbers(stress.flat)}" pbc="T T T" '
                         f'source=dft sid={sid} split=challenge']
                lines.extend(f'{s} {omat.numbers(x)} {omat.numbers(f)}'
                             for s, x, f in zip(species, wrapped, r['forces'], strict=True))
                yield f'{name}:{k.decode()}', '\n'.join(lines) + '\n'
                break
            else:
                raise ValueError(f'Exhausted validation reserve in {name}')


def train_order(parquet, seen):
    cols = ['matpes_id', 'mp_id', 'species', 'functional', 'pbc', 'nsites']
    candidates = []
    start = 0
    for batch in parquet.iter_batches(columns=cols, batch_size=4096):
        for j, r in enumerate(batch.to_pylist()):
            if (r['matpes_id'] in seen.ids or not r['mp_id'] or r['mp_id'] in seen.held_mp
                    or r['functional'] != 'PBE' or not all(r['pbc']) or not 2 <= r['nsites'] <= 32):
                continue
            zs = frozenset(atomic_numbers[s] for s in r['species'])
            if max(zs) > matpes.Z_RANGE[1] or formula(r['species']) in seen.held_formulas:
                continue
            candidates.append(dict(offset=start + j, zset=zs, nsites=r['nsites']))
        start += batch.num_rows
    rare = {z for z, count in matpes.z_counter(candidates).items() if count <= max(64, len(candidates) // 200)}
    return [r['offset'] for r in matpes.stratified_order(candidates, rare)]


def extension(parquet, seen):
    order = train_order(parquet, seen)
    # Keep one batch of reserve rows for the train-only quality filters. The
    # pinned release must fill the quota and match the exact sealed output.
    wanted = set(order[:N_EXTRA + 4096])
    selected = {}
    start = 0
    for batch in parquet.iter_batches(columns=matpes.COLS, batch_size=4096):
        keep = [i for i in range(batch.num_rows) if start + i in wanted]
        for j, r in zip(keep, batch.take(keep).to_pylist()):
            # Original train-only tail guards. No label magnitudes enter either challenge.
            n = r['nsites']
            cell = np.asarray(r['lattice']).reshape(3, 3)
            if (not all(np.isfinite(r[k]).all() for k in ('energy', 'forces', 'stress', 'positions', 'lattice'))
                    or abs(np.linalg.det(cell)) / n < matpes.MIN_VOL_PER_ATOM
                    or abs(r['energy']) / n > matpes.MAX_E_PER_ATOM
                    or np.max(np.abs(r['forces'])) > matpes.MAX_FORCE
                    or np.max(np.abs(matpes.stress_kbar_to_ase(r['stress']))) > matpes.MAX_STRESS):
                continue
            pos = matpes.wrap_positions(r['positions'], r['lattice'])
            # A contact <0.70 Å has |fractional component| <0.5 along every axis
            # whose perpendicular cell height exceeds 1.40 Å. Otherwise use full MIC.
            if np.linalg.norm(np.linalg.inv(cell), axis=0).max() < 1 / 1.4:
                distance = matpes.min_pair_distance_upper(pos, r['lattice'])
            else:
                distance = matpes.ase_min_distance(r['species'], pos, r['lattice'])
            if distance < 0.7:
                continue
            if r['matpes_id'] in seen.ids:
                raise ValueError('Duplicate training ID')
            seen.ids.add(r['matpes_id'])
            seen.add_geometry(r['species'], np.round(pos, 8), cell)
            r['positions'] = pos.tolist()
            selected[start + j] = matpes.row_to_extxyz(r, 'train')
        start += batch.num_rows
    for offset in order:
        if offset in selected:
            yield str(offset), selected.pop(offset)


def save(out, name, rows, quota, prefix=None):
    path = out / name
    indices = path.with_suffix('.rows')
    with path.open('wb') as xyz, indices.open('w', encoding='ascii', newline='\n') as ids:
        if prefix:
            with prefix.open('rb') as f:
                shutil.copyfileobj(f, xyz, 1 << 20)
        for _ in range(quota):
            item = next(rows, None)
            if item is None:
                raise ValueError(f'Insufficient eligible records for {name}')
            index, text = item
            xyz.write(text.encode('ascii'))
            ids.write(index + '\n')
    rows.close()
    if prefix:
        require_hash(indices, '713bd8b4df05444e1e079ed6aa851e2b38468336b641f68793157b50a6cd16ab')
    return omat.sha256(indices)


def prepare(args, out):
    seen = Exclusions()
    train = args.matpes128k / 'train131072.xyz'
    common = seen.read_base(train, validation=False, omat24=False)
    common &= seen.read_base(args.omat24_128k / 'train.xyz', validation=False, omat24=True)
    seen.read_base(args.matpes128k / 'valid512.xyz', validation=True, omat24=False)
    seen.read_base(args.omat24_128k / 'validation.xyz', validation=True, omat24=True)
    parquet = {}
    for split, expected in PARQUET.items():
        path = args.raw_dir / f'{split}.parquet'
        require_hash(path, expected)
        parquet[split] = pq.ParquetFile(path)
        seen.exclude_pilot(parquet[split], split)
    sources = {}
    for temp in (300, 500, 1000):
        path = args.omat_raw_dir / f'val-{temp}.aselmdb'
        expected = omat.SHARDS['val', temp]['data']
        require_hash(path, expected)
        sources[path] = dict(split='val', sha256=expected, sampling_K=temp, calc_id=f'rattled-{temp}-subsampled',
                             url=f'{omat.BASE}241220/omat/val/rattled-{temp}-subsampled.tar.gz')
    offsets = {}
    inputs = BASE.copy()
    if args.reserve_from:
        previous = args.reserve_from
        seen.read_base(previous / 'train262144.xyz', validation=False, omat24=False, prefix=train)
        seen.read_base(previous / 'matpes_challenge.xyz', validation=True, omat24=False)
        seen.read_base(previous / 'omat24_challenge.xyz', validation=True, omat24=True)
        inputs.update(OUTPUT)
        suffix, n_mat, n_om = 'fresh', 364, 4096
    else:
        suffix, n_mat, n_om = 'challenge', N_EVAL, N_EVAL
    offsets[f'matpes_{suffix}'] = save(out, f'matpes_{suffix}.xyz',
                                      matpes_challenge(parquet['validation'], seen, common), n_mat)
    offsets[f'omat24_{suffix}'] = save(out, f'omat24_{suffix}.xyz',
                                      omat_challenge(sources, seen, common, n_om), n_om)
    if not args.reserve_from:
        offsets['train262144'] = save(out, 'train262144.xyz', extension(parquet['train'], seen), N_EXTRA, train)
    outputs = {}
    for stem in offsets:
        path = out / f'{stem}.xyz'
        if path.name in OUTPUT:
            require_hash(path, OUTPUT[path.name])
            outputs[path.name] = OUTPUT[path.name]
        else:
            outputs[path.name] = omat.sha256(path)
        print(f'{outputs[path.name]}  {path.name}', flush=True)
    manifest = dict(matpes=dict(dataset=matpes.REPO, revision=matpes.PINNED_SHA, config='pbe', sha256=PARQUET),
                    omat24={p.name: src for p, src in sources.items()}, inputs=inputs,
                    outputs=outputs,
                    rows_sha256=offsets, rows='Zero-based MatPES parquet offsets (extension only for train), '
                    'or OMat24 shard:key. Challenges are evaluation-only; do not fit or tune on these rows.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='ascii')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ('matpes128k', 'omat24-128k', 'raw-dir', 'omat-raw-dir', 'outdir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--reserve-from', type=Path, help='Exclude all three pinned outputs of the first run')
    args = ap.parse_args()
    out = args.outdir.resolve()
    if out.exists() or out.is_relative_to(Path(__file__).resolve().parents[2]):
        ap.error('Use a new output directory outside the repository')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        prepare(args, Path(tmp))
        Path(tmp).rename(out)


if __name__ == '__main__':
    main()
