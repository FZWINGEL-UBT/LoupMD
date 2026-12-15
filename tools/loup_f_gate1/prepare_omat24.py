#!/usr/bin/env python3
"""Prepare paired OMat24 DFT screens: 4096/512 and nested small/512/128.

Install numpy, ase and lmdb; run with --outdir /path/outside/repo. To extend
without changing either split prefix, use a fresh --outdir, --n-train 32768
and --base-raw-dir /path/to/4096/raw (read-only). The extra training shards
are cached under the new output. These are screens, not the full distribution.

Barroso-Luque et al., Open Materials 2024, arXiv:2410.12771 §§2.2, 2.4.
https://huggingface.co/datasets/facebook/OMAT24 (CC BY 4.0).
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import zlib

import lmdb
import numpy as np
from ase.data import chemical_symbols
from ase.geometry import find_mic
from ase.stress import voigt_6_to_full_3x3_stress


BASE = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/'
# SHA256 of each complete, uncompressed regular file, in archive order.
SHARDS = {
    ('train', 300): {
        'db_424': '4b92ee5b85e4adb861041f0d0bc597f1ed2022950051f3d247b45075cd658f0a',
        'db_170': 'f125c91ff00f50220555a2808bc28ce161adaa8f8d89e12e80c5e9124f82156d',
        'db_82': '8971f035be78909808dad01afb4429deb17f170aa62b1b542ae8795c3629e574',
    },
    ('train', 500): {
        'db_461': '39dab6205feac07683f9b75b28e0a86fc67e72bebc63d3a50c843e6093afd85c',
        'db_316': '7f409561c81056458721e324ab61c30a2873c3dbd7da0341a47ade9464226026',
        'db_462': 'e955c1d67c475809a4491e28b812db87d46f825df8d73b26f58b32814c2142f6',
    },
    ('train', 1000): {
        'db_314': '8522e2067d165272704780cb590dfbd837e03a94b57cde6bdb888047a12785b4',
        'db_350': '3e7dd60ad5f5861d7a68dc8db2072a6482e5747bb68b39d4330a14036cb792ca',
        'db_332': '86280aacda160f6b7b7ac26b7ce439bc739d8de0743f8f2cd213b1cccdf5e9d3',
    },
    ('val', 300): {'data': '2baad54670f6816ae7f12c0c8094f022bb84b11d883509c118b9c4f7f6a3a41b'},
    ('val', 500): {'data': 'b48f7e074463130ca14700dccb6b20d39495fb41688d762e740ed2b95f9c2e20'},
    ('val', 1000): {'data': 'a8d36fbdf0cba838543cc7aad7b26c4e55d91cf860b1f1e5baf7bf19e803c21e'},
}


# Continue each train archive after the original three members. Keep these
# streams out of the round robin until BOTH original splits are selected.
EXTRA_SHARDS = {
    300: {
        'db_425': '995bcf9c04677a01e77258e6e408af35c1785d7f90e9edc92aaa01c8f84e81e4',
        'db_171': 'ae955b5342382e6980ac90a4e98b37ec4339453d8c88112fd98163df55fafa1b',
        'db_243': 'c3c9af92de360e7e0d9af5b71674719d8ca6d54b6f7b5d64cc5dc654f227cd95',
        'db_116': '7ace40c9b77561c43b25b7aa8dc33246ad79096c0122353ee1296dfcec84b4c0',
        'db_261': '33b531b014652c0d9742695b04d2ab5015181a28e3764d3431bcf7c193a3dcb2',
    },
    500: {
        'db_317': 'f335ad95f6a79fb41ab7e6c948bfc2a9a348b978d1808010f5b88d084b31fb42',
        'db_82': 'be3f1aec5572c523fa3cf3d33e75e1bb37e36cbb41591ff90389859b68fdd80f',
        'db_463': 'a85249794e979320d31adc24241122429579ac0fca52a0875559f32b541754f7',
        'db_39': 'd69b0a8f03556a2633c625f159d31de478588142889849bb1afbc3d47228efe2',
        'db_225': 'e4466f41162a77b830580408a1da8147ac32eaa869dbc01fffb3a28d746c7cf4',
    },
    1000: {
        'db_315': 'a8513b731eb3154194a7cd3664b2f4a67eb5cd4e3d85dcb409029e7210bd6f0f',
        'db_351': '20ce748289c65a366bb52510f86a07492a9a468e091054a0e6969c03f82eabc6',
        'db_333': '4e66a3e6e0ffd35035c80b56bd1ebf055d48aca62fa6feaf6f48f8ab4591b557',
        'db_0': '55436e16c28427a8f95f05afb924225ae52e5fc5acd96d62fa2dd7bec6a5ade6',
    },
}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(raw, split, temp, shards, base_raw, extended):
    prefix = '241018/omat/train' if split == 'train' else '241220/omat/val'
    calc = f'rattled-{temp}-subsampled'
    url = f'{BASE}{prefix}/{calc}.tar.gz'
    sources = {}
    needed = {}
    if extended and split == 'train':
        shards = shards | EXTRA_SHARDS[temp]
    for i, (db, digest) in enumerate(shards.items(), 1):
        suffix = '' if i == 1 else f'-{i}'
        cache = base_raw if base_raw and i <= 3 else raw
        path = cache / f'{split}-{temp}{suffix}.aselmdb'
        member = f'{calc}/{db}.aselmdb'
        sources[path] = dict(url=url, member=member, sha256=digest, calc_id=calc,
                             sampling_K=temp, split=split)
        if i > 3:
            sources[path]['extension'] = True
        if not path.exists():
            if cache == base_raw:
                raise FileNotFoundError(f'Missing read-only base shard: {path}')
            needed[member] = path
        elif sha256(path) != digest:
            raise ValueError(f'Bad cached SHA256: {path}')
    if not needed:
        return sources

    # Six bounded prefixes, not six multi-GB archives. Never extract paths,
    # links, sparse entries, lock files or any other unlisted tar member.
    cap = 210_000_000 if len(shards) > 3 else 120_000_000
    with urlopen(Request(url, headers={'Range': f'bytes=0-{cap-1}'}), timeout=90) as stream:
        if stream.status != 206 or not 0 < int(stream.headers['Content-Length']) <= cap:
            raise ValueError(f'Expected bounded HTTP range from {url}')
        with tarfile.open(fileobj=stream, mode='r|gz', bufsize=262144) as archive:
            for m in archive:
                if m.isdir() or (m.isfile() and m.size <= 1_000_000 and m.name.endswith(('.aselmdb-lock', '.npz'))):
                    continue
                if not m.isfile() or m.issparse() or not 0 < m.size <= 150_000_000:
                    raise ValueError(f'Unexpected tar member: {m.name}')
                if m.name not in needed:
                    if m.name not in {s['member'] for s in sources.values()}:
                        raise ValueError(f'Unpinned archive member: {m.name}')
                    continue
                path = needed.pop(m.name)
                h = hashlib.sha256()
                with archive.extractfile(m) as db, NamedTemporaryFile(dir=raw) as tmp:
                    while block := db.read(262144):
                        h.update(block)
                        tmp.write(block)
                    if tmp.tell() != m.size or h.hexdigest() != sources[path]['sha256']:
                        raise ValueError(f'Incomplete or changed DB: {m.name}')
                    tmp.flush()
                    path.hardlink_to(tmp.name)
                if not needed:
                    return sources
    raise ValueError(f'Missing archive members: {list(needed)}')


def candidates(sources, split, stack, extension=False):
    # Deterministic shuffle within each shard, even if LMDB insertion order
    # groups related materials. Skip all non-row (non-numeric) metadata keys.
    for path, src in sources.items():
        if src['split'] != split or src.get('extension', False) != extension:
            continue
        name = path.name
        env = stack.enter_context(lmdb.open(str(path), readonly=True, lock=False, subdir=False))
        txn = stack.enter_context(env.begin())
        keys = [k for k in txn.cursor().iternext(values=False) if k.isdigit()]
        keys.sort(key=lambda k: hashlib.sha256(name.encode() + b':' + k).digest())
        src['rows'] = len(keys)
        yield name, txn, iter(keys)


def geometry(z, pos, cell, volume):
    # MIC for skew cells; sorted species-labelled distances are invariant to
    # permutation, cell wrapping, origin and rotation. Include volume as well.
    i, j = np.triu_indices(len(z), 1)
    _, d = find_mic(pos[j] - pos[i], cell)
    pair = 100 * np.minimum(z[i], z[j]) + np.maximum(z[i], z[j])
    order = np.lexsort((d, pair))
    h = hashlib.sha256(np.array([round(volume * 1e6)], dtype='<i8'))
    h.update(pair[order].astype('<i8'))
    h.update(np.rint(d[order] * 1e6).astype('<i8'))
    return h.hexdigest(), float(d.min())


def select(streams, sources, count, seen, train=None):
    selected, rejected = [], Counter()
    if train is not None:
        small_z = set().union(*(r['elements'] for r in train[:512]))
        full_z = set().union(*(r['elements'] for r in train))
    cursor = 0
    for _ in range(count):
        while streams:
            cursor %= len(streams)
            name, txn, keys = streams[cursor]
            key = next(keys, None)
            if key is None:
                streams.pop(cursor)
                continue
            # These pinned ASE DBs store zlib-compressed plain JSON, not pickle.
            row = json.loads(zlib.decompress(txn.get(key)))
            data = row['data']
            if data['calc_id'] != sources[name]['calc_id'] or data['task_type'] != 'Static':
                raise ValueError(f'Unexpected OMat24 calculation in {name}:{key}')
            sid, parent = data['sid'], data['parent_id']
            agm = parent.split('_', 1)[0]
            if not agm.startswith('agm') or not agm[3:].isdigit():
                raise ValueError(f'Unknown Alexandria parent: {parent}')
            if sid in seen['sid'] or agm in seen['agm']:
                rejected['duplicate_sid_or_parent'] += 1
                continue
            z = np.asarray(row['numbers'])
            n = len(z)
            if not (2 <= n <= 32 and 1 <= z.min() and z.max() <= 89 and row['pbc'] == [True]*3):
                rejected['size_species_or_pbc'] += 1
                continue
            elements = sorted(set(row['numbers']))
            if train is not None and not (small_z if len(selected) < 128 else full_z).issuperset(elements):
                rejected['unknown_element'] += 1
                continue
            cell, pos, force, stress = (np.asarray(row[k], float) for k in ('cell', 'positions', 'forces', 'stress'))
            energy = row['energy']  # uncorrected total, NOT energy_corrected_mp2020; trainer fits E0
            if cell.shape != (3, 3) or pos.shape != (n, 3) or force.shape != (n, 3) or stress.shape != (6,):
                raise ValueError(f'Malformed ASE row: {name}:{key}')
            if not all(np.isfinite(a).all() for a in (energy, cell, pos, force, stress)):
                rejected['nonfinite'] += 1
                continue
            volume = float(abs(np.linalg.det(cell)))
            fmax = float(np.linalg.norm(force, axis=1).max())
            smax = float(np.abs(stress).max())
            if not (3 <= volume/n <= 120 and -30 <= energy/n <= 0 and fmax <= 50 and smax <= 0.5):
                rejected['volume_or_label_outlier'] += 1
                continue
            inv = np.linalg.inv(cell)
            if np.linalg.norm(inv, axis=0).max() > 1:
                rejected['cell_height_below_1A'] += 1
                continue
            geom, dmin = geometry(z, pos, cell, volume)
            if dmin < 0.75 or geom in seen['geom']:
                rejected['close_contact_or_duplicate_geometry'] += 1
                continue
            seen['sid'].add(sid)
            seen['agm'].add(agm)
            seen['geom'].add(geom)
            wrapped = (pos @ inv % 1) @ cell
            # ASE Voigt xx yy zz yz xz xy -> full symmetric tensor for both
            # ASE extxyz and the trainer. No pressure sign flip or shear factor.
            tensor = voigt_6_to_full_3x3_stress(stress)
            lines = [str(n), f'Lattice="{numbers(cell.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
                     f'energy={energy!r} stress="{numbers(tensor.flat)}" pbc="T T T" source=dft sid={sid}']
            lines.extend(f'{chemical_symbols[a]} {numbers(p)} {numbers(f)}' for a, p, f in zip(z, wrapped, force))
            selected.append(dict(shard=name, key=int(key), sid=sid, parent_id=parent, agm=agm,
                                 sampling_K=sources[name]['sampling_K'], elements=elements, nsites=n,
                                 geom_sha256=geom, min_pair_A=dmin, energy_eV=energy, max_force_eV_A=fmax,
                                 max_abs_stress_eV_A3=smax, xyz='\n'.join(lines) + '\n'))
            cursor += 1
            break
        else:
            raise ValueError(f'Exhausted eligible shards after selecting {len(selected)}/{count}')
    return selected, rejected


def numbers(values):
    return ' '.join(repr(float(x)) for x in values)


def save(out, train, valid):
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split, rows in (('train', train), ('validation', valid)):
        path = out / f'{split}.xyz'
        with path.open('w', encoding='ascii', newline='\n') as f:
            f.writelines(r['xyz'] for r in rows)
        systems = {tuple(r['elements']) for r in rows}
        pairs = {p for system in systems for p in combinations_with_replacement(system, 2)}
        summary = dict(file=path.name, sha256=sha256(path), n_selected=len(rows),
                       sampling_K=Counter(r['sampling_K'] for r in rows),
                       nsites=Counter(r['nsites'] for r in rows),
                       element_frames=Counter(z for r in rows for z in r['elements']),
                       chemical_systems=len(systems), composition_pairs=len(pairs),
                       unique_parents=len({r['agm'] for r in rows}),
                       min_pair_A=min(r['min_pair_A'] for r in rows))
        if split == 'train':
            train_systems, train_pairs = systems, pairs
        else:
            summary.update(unseen_systems=len(systems - train_systems), unseen_pairs=len(pairs - train_pairs),
                           overlap={k: len({r[k] for r in train} & {r[k] for r in valid})
                                    for k in ('sid', 'agm', 'parent_id', 'geom_sha256')})
        summaries[split] = summary
        print(path, len(rows), 'frames,', len(summary['element_frames']), 'elements,', summary['sha256'])
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir', type=Path, required=True)
    ap.add_argument('--n-train', type=int, choices=(4096, 32768), default=4096)
    ap.add_argument('--base-raw-dir', type=Path, help='reuse all original DBs read-only')
    args = ap.parse_args()
    out = args.outdir.resolve()
    if args.base_raw_dir and args.base_raw_dir.resolve() == out / 'raw':
        ap.error('Use a fresh output directory distinct from the original split')
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        ap.error('Use a data directory outside the repository')
    raw = out / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    dbs = {}
    for (split, temp), shards in SHARDS.items():
        dbs.update(fetch(raw, split, temp, shards, args.base_raw_dir, args.n_train > 4096))
    sources = {path.name: src for path, src in dbs.items()}
    seen = {k: set() for k in ('sid', 'agm', 'geom')}
    with ExitStack() as stack:
        streams = list(candidates(dbs, 'train', stack))
        train, tr_reject = select(streams, sources, 4096, seen)
        valid, va_reject = select(list(candidates(dbs, 'val', stack)), sources, 512, seen, train)
        if args.n_train > len(train):
            # Resume the same LMDB key iterators. Validation parents, IDs and
            # geometries now belong to `seen` too, so no extension can leak.
            streams.extend(candidates(dbs, 'train', stack, extension=True))
            more, rejected = select(streams, sources, args.n_train - len(train), seen)
            train.extend(more)
            tr_reject.update(rejected)
    manifest = {
        'dataset': 'https://huggingface.co/datasets/facebook/OMAT24',
        'license': 'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/',
        'citation': 'Barroso-Luque et al., Open Materials 2024, https://arxiv.org/abs/2410.12771',
        'sources': sources, 'validation_correction': 'https://github.com/FAIR-Chem/fairchem/issues/942',
        'changes': 'Static VASP PBE/PBE+U rattled subsamples only. Wrapped Cartesian positions, unchanged cell, converted to extxyz.',
        'units': {'energy': 'ASE energy, uncorrected total eV; no E0 subtraction',
                  'positions_cell': 'Angstrom, cell vectors in rows', 'forces': 'eV/Angstrom, -dE/dr',
                  'stress': 'eV/Angstrom^3, +dE/deps/V = -virial/V; ASE xx yy zz yz xz xy expanded to 3x3'},
        'selection': 'Round robin across shards, keys sorted by SHA256(filename:key); globally unique SID, Alexandria agm prefix and periodic geometry (volume and species-labelled MIC distances at 1e-6). Validation requires only known elements, not known pairs. Small splits are exact prefixes.',
        'rejected': {'train': tr_reject, 'validation': va_reject},
        'splits': save(out, train, valid),
        'small': save(out / 'small', train[:512], valid[:128]),
    }
    for split, rows in (('train', train), ('validation', valid)):
        for r in rows:
            del r['xyz']
        manifest['splits'][split]['selected'] = rows
    if args.n_train > 4096:
        manifest['selection'] += ' Freeze 4096 train and 512 validation first, then resume train with additional shards.'
    with (out / 'provenance.json').open('w') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
