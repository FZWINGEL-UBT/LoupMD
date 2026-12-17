#!/usr/bin/env python3
"""Prepare nested, formula-held-out OMol25/SPICE transfer probes (CPU, NumPy+PyArrow).

  python prepare_molecular_transfer.py --history-root CACHE --raw RAW --outdir FRESH --download

Only the periodic MatPES/OMat24 TRAIN lineages represented below, or scratch,
are eligible. Do not initialize from a molecular model, rMD17 adaptation,
MH-1, OFF, distilled specialist, or any parent with unknown provenance. Use
identical epochs, examples, batches, seeds and optimizer on the paired runs;
fit atomic offsets on each training prefix only, --wS 0. No TEST labels are
emitted in ordinary preparation. Keep the final lock intact through selection.

CC BY 4.0, OpenFF (Jennifer A. Clark et al.), descent-format-spice, derived
from OMol25 (arXiv:2505.08762 §§2.5–6), recomputed SPICE2 geometries (Eastman
et al., DOI:10.1021/acs.jctc.4c00794). These are NOT the original SPICE D3
labels. OpenFF Descent units and sign: github.com/openforcefield/descent,
descent/targets/energy.py, Entry. Transformation: metadata/geometry controls,
nested partitions, kcal/mol to eV and nonperiodic extended XYZ. Source energy,
coordinates and force arrays have float32 precision. No centering or clipping.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq


URL = 'https://huggingface.co/datasets/openforcefield/descent-format-spice'
REV = 'df0c8e3448e0bb9245e92cc0493d8be03417194d'
METHOD = 'ORCA 6.0.0, RI-J/COSX, omegaB97M-V/def2-TZVPD (OMol25)'
KCAL_MOL_TO_EV = 4184 / (6.02214076e23 * 1.602176634e-19)
SEED = 'Loup-F/OMol25-SPICE/train-only/formula-v1'
# Exclude Lowdin charges, all other coordinate/label groups and the upstream
# validation split. The second metadata group covers the entire third label
# group. Half-open intervals; pin each range rather than claiming full hashes.
FILES = {
    'metadata': ('metadata/train-00000-of-00003.parquet', 210567922, [
        (53945791, 55946567, '539cca7d420ccb2cbe3e199cf8ea81396c15d7d8b4b173cd8657c9252026710e'),
        (101318950, 104289606, 'c1839dd6c6ae5e02b0102e29d067498faba1c8fd24f2484d6dc4109755a2fa90'),
        (210436850, 210567922, '1f14dafc70db4b57054d2bb2fd09f474c482b3e16a49d1cc03b1c302cf40344a')]),
    'descent_data': ('descent_data/train-00000-of-00005.parquet', 349045356, [
        (157127867, 240290219, 'c0b027e0b033b375edef0d89981d80361444c06d4200fb977ea68481da4d04ff'),
        (348914284, 349045356, 'e89efc5687d351833ee6da02863fd014cec550be11bd3f6fa8ed72549050ba41')]),
}
FIRST, N = 180098, 90049
# 64 * 16 frames per reserve. Use separate chemistry quotas so a small
# treatment set is not accidentally missing sulfur/fluorine chemistry.
HOLDOUT = {'CHNO': 32, 'F_without_S': 10, 'S_with_or_without_F': 22}
SIZES = (1024, 4096, 16384)
ELEMENTS = 'CHNOFS'
NUMBER = dict(zip(ELEMENTS, (6, 1, 7, 8, 9, 16)))
LEDGERS = {
    'loup-f-million/data/matpes.csv': '10a519a43be7671f3f3cdd97be7b768d2fb7009ee9c4482749152d35a91e8e0a',
    'loup-f-million/data/omat24.csv': 'df68b307541c944978f5008739ef374c5a28a3db4bbdfea3236aeb5632d652a8',
    'loup-f-tensor/data/extra/matpes.csv': '16331f2e4b7d88edbc267de46702b77a27418752065a04fffd028093bf076b70',
    'loup-f-tensor/data/extra/omat24.csv': 'e2264ff08a64d3873109aa57225eefac14c3dd3b786b826dc5930cfaee35ba9b',
    'loup-f-radial-data/extra/omat24.csv': 'ed8d99b7ae4d2a7670c035aab9bedf8c84ee9e1771151f7d087ff90f2ca9f84f',
    'loup-f2-data/diverse65/random/omat24.csv': '6b14f66553fe3473b445c29f865942d63f10017c885aa24080007366964a4d5b',
    'loup-f2-data/diverse65/stratified/omat24.csv': '90bfb4579fa7de8fa3820f106df05515652d3afb811d5ce3c1c6811f00e6c06d',
    'loup-f-balance/data/append.csv': 'f25f570d3ea7dcacc9bcebc60a7afbc62674ca295ed5454244d7ce46bf10efa8',
    'loup-f-mp/data/append.csv': '4ba1ce12a58b0bf241fed4fd3687a84eb7dfd2af521c2b6762c88b0bec810dab',
    'loup-f-context/data/new.csv': '9f9848b2181795ba38c62705d2945659b506e39a452a6cbd1189345265458b52',
}
PREVIOUS = {
    'loup-f-large/matpes128k/train131072.xyz': '4611e13b279f514f307fc66ab2dd81994e472aac4480a9a50c31c2f159b1dc83',
    'loup-f-large/omat24_128k/train.xyz': '5fcf667e5c0fc498fa4692ec82455e90a408786b025028d175e820605597dca4',
    'loup-f-gate1/data/n3tbu/train.xyz': '4f48ab5ead291622b2ecc861d422e4720ac6a2b67ac8ad57bc3a095ada24a486',
}
RMD = 'loup-f-qualify/Molecules/qualification_molecules_sources.csv'
RMD_HASH = '6995df9d23e102470ebf817ebf2723e9a12c2fe796d85bcff01d0477790f5898'


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        while data := f.read(1 << 20):
            h.update(data)
        return h.hexdigest()


def rank(key):
    return hashlib.sha256(f'{SEED}:{key}'.encode()).digest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')


def check_range(src, dest, length, expected):
    h = hashlib.sha256()
    while length:
        block = src.read(min(length, 1 << 20))
        require(block, 'short source range')
        h.update(block)
        if dest is not None:
            dest.write(block)
        length -= len(block)
    require(h.hexdigest() == expected, 'source range digest mismatch')


def parquet(raw, key, download):
    path = raw/f'{key}.sparse'
    relative, size, ranges = FILES[key]
    if not path.exists() and download:
        with TemporaryDirectory(dir=raw) as tmp:
            staged = Path(tmp)/path.name
            with staged.open('xb') as f:
                for lo, hi, expected in ranges:
                    req = Request(f'{URL}/resolve/{REV}/{relative}', headers={'Range': f'bytes={lo}-{hi-1}'})
                    with urlopen(req, timeout=60) as response:
                        require(response.status == 206 and response.headers.get('Content-Range') ==
                                f'bytes {lo}-{hi-1}/{size}', f'bad range response: {key}')
                        f.seek(lo)
                        check_range(response, f, hi-lo, expected)
            staged.rename(path)
    else:
        require(path.stat().st_size == size, f'incorrect sparse file length: {key}')
        with path.open('rb') as f:
            for lo, hi, expected in ranges:
                f.seek(lo)
                check_range(f, None, hi-lo, expected)
    return pq.ParquetFile(path)


def formula(counts, reduce=True):
    divisor = math.gcd(*counts.values()) if reduce else 1
    return ''.join(f'{x}{counts[x]//divisor}' for x in sorted(counts) if counts[x])


@lru_cache(maxsize=2048)
def composition(s):
    pairs = re.findall(r'([A-Z][a-z]?)([0-9]*)', s)
    require(pairs and ''.join(x+n for x, n in pairs) == s, f'bad formula: {s}')
    return {x:int(n or 1) for x, n in pairs}


def history(root):
    # Reduced formula is more restrictive than exact atom counts. This veto
    # also covers isomers, proton rearrangements at fixed composition, atom
    # reindexing and any number of identical molecules in a periodic cell.
    veto = set()
    for path, sha in {**LEDGERS, **PREVIOUS, RMD:RMD_HASH}.items():
        src = root/path
        require(digest(src) == sha, f'changed history: {path}')
        with src.open() as f:
            if path == RMD:
                for row in csv.DictReader(f):
                    veto.add(formula({e:int(row[e]) for e in 'CHNO'}))
            elif path in LEDGERS:
                reader = csv.reader(f)
                col = next(reader).index('reduced_formula')
                for row in reader:
                    s = row[col]
                    if 'H' in s and 'C' in s and re.fullmatch('[CHNOFS0-9]+', s):
                        veto.add(formula(composition(s)))
            else:
                for n in f:
                    next(f)
                    counts = Counter(next(f).split(None, 1)[0] for _ in range(int(n)))
                    if 'H' in counts and 'C' in counts and counts.keys() <= set(ELEMENTS):
                        veto.add(formula(counts))
    return veto


@lru_cache(maxsize=None)
def symbols(smiles):
    # OpenFF encodes hydrogens explicitly and atom maps, not SMILES traversal,
    # give the coordinate order. Validate complete bijections on accepted rows.
    mapped = sorted((int(i), z.upper()) for z, i in re.findall(r'\[([a-zA-Z])[@+\-\d]*:(\d+)\]', smiles))
    require(len(mapped) == smiles.count('[') and all(j == i for i,(j,_) in enumerate(mapped, 1)),
            f'bad OpenFF atom maps: {smiles}')
    return tuple(z for _,z in mapped)


def family(s):
    return 'S_with_or_without_F' if 'S' in s else 'F_without_S' if 'F' in s else 'CHNO'


def fingerprint(z, p):
    # Sorted species-labelled distances, invariant to orientation, translation
    # and permutation. Formula grouping is the stronger cross-split safeguard.
    i, j = triangles(len(z))
    delta = p[i]-p[j]
    d2 = np.einsum('ij,ij->i', delta, delta)
    require(d2.min() > .5**2 and np.isfinite(d2).all(), 'invalid geometry')
    a = np.fromiter((NUMBER[x] for x in z), np.int64, len(z))
    a, b = a[i], a[j]
    codes = (np.minimum(a,b)*32+np.maximum(a,b)) << 32
    codes += np.rint(np.sqrt(d2)*1e5).astype(np.int64)
    codes.sort()
    return hashlib.sha256(codes.astype('<i8', copy=False)).hexdigest()


@lru_cache(maxsize=None)
def triangles(n):
    return np.triu_indices(n, 1)


def group_array(group, name):
    a = group[name].combine_chunks()
    require(not a.null_count and not a.values.null_count, f'missing {name}')
    return a.values.to_numpy(), a.offsets.to_numpy()


def candidates(raw, download, veto):
    meta = parquet(raw, 'metadata', download)
    names = [name for name in meta.schema_arrow.names if name != 'lowdin_charges']
    m = meta.read_row_group(1, columns=names).slice(FIRST-meta.metadata.row_group(0).num_rows, N)
    require(len(m) == N and set(m['OMol25_split'].to_pylist()) == {'train'} and
            set(m['OMol25_data_id'].to_pylist()) == {'spice'}, 'not pure OMol25 SPICE TRAIN')
    for field in ('OMol25_id', 'OpenFF_id'):
        require(not m[field].null_count and len(m[field].unique()) == N, f'duplicate {field}')
    dataset = parquet(raw, 'descent_data', download)
    require(sum(dataset.metadata.row_group(i).num_rows for i in range(2)) == FIRST, 'bad source offset')
    g = dataset.read_row_group(2, columns=['smiles','coords'])
    require(g['smiles'].equals(m['smiles']), 'metadata and label rows not aligned')
    coords, ix = group_array(g, 'coords')
    counts, groups, seen = Counter(), defaultdict(list), set()
    for batch in m.to_batches(4096):
        for r in batch.to_pylist():
            i = counts['total']
            counts['total'] += 1
            if not (r['charge'] == r['smiles_formal_charge'] == 0 and r['OpenFF_spin=1'] is True
                    and r['smiles_charge_matches'] and r['smiles_sanitizes'] and r['smiles_radical'] is False
                    and r['smiles_n_orphaned_h'] == 0 and r['smiles_n_fragments'] == 1 and '.' not in r['smiles']):
                counts['state_or_fragment'] += 1
                continue
            c = composition(r['formula'])
            if not ({'C','H'} <= c.keys() <= set(ELEMENTS)):
                counts['chemistry'] += 1
                continue
            reduced = formula(c)
            if reduced in veto:
                counts['history'] += 1
                continue
            z = symbols(r['smiles'])
            require(Counter(z) == c and sum(NUMBER[x] for x in z)%2 == 0, 'SMILES formula/spin mismatch')
            p = coords[ix[i]:ix[i+1]].reshape(len(z),3)
            geometry = fingerprint(z, p.astype(float))
            if geometry in seen:
                counts['duplicate_geometry'] += 1
                continue
            seen.add(geometry)
            groups[reduced].append(dict(source_index=FIRST+i, OMol25_id=r['OMol25_id'], OpenFF_id=r['OpenFF_id'],
                formula=r['formula'], reduced_formula=reduced, family=family(reduced), mapped_smiles=r['smiles'],
                charge=0, total_spin=0, multiplicity=1, atoms=len(z), geometry_sha256=geometry))
    counts['eligible'] = len(seen)
    return dataset, groups, counts, coords, ix


def split(groups):
    # Label-blind: hold out entire reduced formulas, not merely SMILES or
    # contiguous conformers. Use formula as the sampling/uncertainty cluster:
    # multiple mapped SMILES need not mean multiple independent molecules.
    reserves = {'test': [], 'dev': []}
    training = []
    for key in groups:
        groups[key].sort(key=lambda r: rank(r['OMol25_id']))
    for chem, quota in HOLDOUT.items():
        keys = sorted((k for k in groups if family(k) == chem and len(groups[k]) >= 16), key=rank)
        require(len(keys) > 2*quota, f'insufficient {chem} coverage')
        for part in reserves:
            selected, keys = keys[:quota], keys[quota:]
            for k in selected:
                reserves[part].extend(groups[k][:16])
        training.extend(keys)
    # Cycle once through all remaining formulas before repeating any. Shuffle
    # within each cycle independently of energy/forces. Prefixes are nested.
    train = []
    for n in range(50):
        train.extend(sorted((groups[k][n] for k in training if n < len(groups[k])), key=lambda r:rank(r['OpenFF_id'])))
        if len(train) >= SIZES[-1]:
            break
    require(len(train) >= SIZES[-1], 'insufficient TRAIN examples')
    parts = {'train':train[:SIZES[-1]], **reserves}
    for field in ('OMol25_id', 'OpenFF_id', 'geometry_sha256', 'mapped_smiles', 'formula', 'reduced_formula'):
        seen = set()
        for data in parts.values():
            keys = {r[field] for r in data}
            require(seen.isdisjoint(keys), f'split collision: {field}')
            seen.update(keys)
    return parts


def summarize(rows):
    a = np.array([[composition(r['formula']).get(x,0) for x in ELEMENTS] for r in rows])
    require(np.linalg.matrix_rank(a) == len(ELEMENTS), 'insufficient composition rank')
    return dict(frames=len(rows), atoms=int(a.sum()), reduced_formulas=len({r['reduced_formula'] for r in rows}),
                distinct_mapped_smiles=len({r['mapped_smiles'] for r in rows}), by_chemistry=Counter(r['family'] for r in rows),
                by_element=dict(zip(ELEMENTS,a.sum(axis=0).tolist())))


def labels(dataset, rows):
    # Parquet pages are shared; gather only requested TRAIN/DEV indices before
    # exposing arrays. The withheld indices are not scored or serialized.
    indices = [r['source_index']-FIRST for r in rows]
    y = dataset.read_row_group(2, columns=['energy','forces']).take(indices)
    e, ei = group_array(y, 'energy')
    f, fi = group_array(y, 'forces')
    require((np.diff(ei)==1).all() and np.isfinite(e).all() and np.isfinite(f).all(), 'invalid source labels')
    return e.astype(float)*KCAL_MOL_TO_EV, f.astype(float)*KCAL_MOL_TO_EV, fi


def emit(dataset, rows, coords, offsets, out, tag, sizes):
    e, f, fi = labels(dataset, rows)
    # Every XYZ is independently readable; emit each frame once and copy the
    # exact prefix bytes into the smaller training files at the two cuts.
    dest = out/(f'train{sizes[-1]}.xyz' if tag == 'train' else f'{tag}.xyz')
    with dest.open('xb') as dst:
        for j,r in enumerate(rows):
            i = r['source_index']-FIRST
            z = symbols(r['mapped_smiles'])
            p = coords[offsets[i]:offsets[i+1]].reshape(len(z),3)
            force = f[fi[j]:fi[j+1]].reshape(len(z),3)
            lines = [str(len(z)), f'Properties=species:S:1:pos:R:3:forces:R:3 pbc="F F F" energy={e[j]:.17g} '
                     f'charge=0 total_spin=0 multiplicity=1 sid=omol25_spice_{r["OMol25_id"]}']
            lines.extend(x+' '+' '.join(f'{v:.17g}' for v in (*pos,*ff)) for x,pos,ff in zip(z,p,force))
            dst.write(('\n'.join(lines)+'\n').encode())
            if j+1 in sizes[:-1]:
                dst.flush()
                with dest.open('rb') as src, (out/f'train{j+1}.xyz').open('xb') as prefix:
                    while block := src.read(1 << 20):
                        prefix.write(block)


def prepare(args, out):
    veto = history(args.history_root)
    dataset, groups, counts, coords, ix = candidates(args.raw, args.download, veto)
    parts = split(groups)
    stats = {f'train{n}':summarize(parts['train'][:n]) for n in SIZES}
    stats.update({tag:summarize(parts[tag]) for tag in ('dev','test')})
    for name, rows in parts.items():
        with (out/f'{name}.csv').open('x',newline='') as fp:
            w = csv.DictWriter(fp, ['frame',*rows[0]], lineterminator='\n')
            w.writeheader()
            for i,r in enumerate(rows):
                w.writerow(dict(frame=i, **r))
    write_json(out/'lock.json', dict(source=URL, revision=REV, files=FILES, method=METHOD, license='CC-BY-4.0',
        history={**LEDGERS, **PREVIOUS, RMD:RMD_HASH}, veto=sorted(veto),
        permitted_parents='scratch or documented periodic-only MatPES/OMat24 TRAIN covered by pinned histories; no teachers, distilled or molecular checkpoints',
        first_source_index=FIRST, source_rows=N, seed=SEED, eligibility=counts, partitions=stats,
        test_and_dev_each=HOLDOUT, frames_per_reserve_formula=16, ledger_sha256={p.name:digest(p) for p in out.glob('*.csv')},
        labels='OpenFF float32; source energy kcal/mol and force kcal/mol/A converted to eV and eV/A. No stress. Coordinates in A.',
        kcal_mol_to_eV=KCAL_MOL_TO_EV, method_reference='https://arxiv.org/abs/2505.08762',
        spin='OpenFF_spin=1 plus non-radical and electron parity checks. Multiplicity 1; total S=0.'))
    lock = digest(out/'lock.json')
    print('lock', lock, counts, stats, flush=True)
    if args.release_test:
        require(args.release_test == lock, 'explicit frozen lock SHA256 required to release TEST')
        emit(dataset, parts['test'], coords, ix, out, 'test', (len(parts['test']),))
    else:
        for part, sizes in [('train', SIZES), ('dev', (len(parts['dev']),))]:
            emit(dataset, parts[part], coords, ix, out, part, sizes)
    sums = {p.name:digest(p) for p in out.glob('*.xyz')}
    write_json(out/'sha256.json', dict(lock_sha256=lock, xyz_sha256=sums))
    print(sums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('history-root', 'raw', 'outdir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--download', action='store_true', help='fetch only pinned TRAIN ranges (~89 MB)')
    parser.add_argument('--release-test', metavar='LOCK_SHA256', help='final authorized release ONLY, to a different fresh directory')
    args = parser.parse_args()
    require(not args.outdir.exists(), 'choose a new destination')
    args.raw.mkdir(parents=True, exist_ok=True)
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.outdir.parent) as tmp:
        path = Path(tmp)/'release'
        path.mkdir()
        prepare(args, path)
        path.rename(args.outdir)


if __name__ == '__main__':
    main()
