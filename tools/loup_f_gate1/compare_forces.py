#!/usr/bin/env python3
"""Score a force CSV, optionally producing it with native Loup-F or native MACE.

    make bin/loup_f_forces ARCH=sm_89
    python compare_forces.py valid.xyz ema.csv --loup-f final.loupf --head matpes
    python compare_forces.py valid.xyz native.csv --mace matpes-pbe --head default --bundles reference.loup
    python compare_forces.py valid.xyz native.csv
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols
from ase.io import iread
from ase.io.extxyz import key_val_str_to_dict

COLUMNS = 'frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def properties(line):
    # The frozen validation sets use six-component stress, not ASE's 3x3 form.
    return key_val_str_to_dict(re.sub(r'(?<!\S)stress\s*=', 'unused_stress=', line))


def statistics(ref, err):
    if not len(err):
        return {'n_atoms': 0, 'SSE_eV2': 0.}
    sse = np.sum(err * err)
    norm = np.sum(ref * ref)
    absolute = np.abs(err)
    return dict(n_atoms=len(err), count_components=err.size, SSE_eV2=sse,
                MAE_meV_A=1000 * absolute.mean(), RMSE_meV_A=1000 * np.sqrt(sse / err.size),
                signed_mean_meV_A=1000 * err.mean(),
                signed_along_ref_sign_meV_A=1000 * np.einsum('ij,ij->', err, np.sign(ref)) / err.size,
                relative_RMS=np.sqrt(sse / norm) if norm else 'undefined',
                worst_component_meV_A=1000 * absolute.max(),
                **{f'p{q}_meV_A': 1000 * v for q, v in zip((50, 90, 95, 99), np.percentile(absolute, (50, 90, 95, 99)))})


def score(path, frames, xyz_sha, head, expected_sha, *, by_element=False):
    meta = {}
    n = sum(map(len, frames))
    values = np.empty((n, 6))
    with path.open() as f:
        line = f.readline()
        while line.startswith('# '):
            key, value = line[2:].strip().split('=', 1)
            if key in meta or not value:
                raise ValueError(f'empty or repeated header {key}')
            meta[key] = value
            line = f.readline()
        if line.strip() != COLUMNS or not {'model', 'head'} <= meta.keys():
            raise ValueError('invalid CSV header')
        if head and head != meta['head']:
            raise ValueError('CSV head mismatch')
        if meta.get('xyz_sha256') != xyz_sha or not re.fullmatch('[0-9a-f]{64}', meta.get('ckpt_sha256', '')):
            raise ValueError('wrong validation file or missing/invalid checkpoint SHA-256')
        if expected_sha and meta['ckpt_sha256'] != expected_sha:
            raise ValueError('checkpoint/bundle SHA-256 mismatch')
        rows = csv.reader(f)
        k = 0
        for i, atoms in enumerate(frames):
            for j, z in enumerate(atoms.numbers):
                row = next(rows, [])
                if len(row) != 9 or tuple(map(int, row[:3])) != (i, j, z):
                    raise ValueError(f'missing or misaligned row at frame {i} atom {j}')
                values[k] = row[3:]
                k += 1
            if not np.allclose(values[k-len(atoms):k, :3], atoms.get_forces(apply_constraint=False), rtol=0, atol=1e-12):
                raise ValueError(f'reference force mismatch at frame {i}')
        if next(rows, None) is not None or not np.isfinite(values).all():
            raise ValueError('extra CSV rows or nonfinite forces')
    ref = values[:, :3]
    err = values[:, 3:] - ref
    overall = statistics(ref, err)
    total = overall['SSE_eV2']
    lengths = np.sqrt(np.sum(ref * ref, axis=1))
    bins = []
    for lo, hi in [(0, .5), (.5, 1), (1, 2), (2, 5), (5, None)]:
        mask = (lengths >= lo) & (lengths < (hi or np.inf))
        st = statistics(ref[mask], err[mask])
        sse = st.pop('SSE_eV2')
        bins.append(dict(st, bin_eV_A=[lo, hi], atom_share=st['n_atoms'] / n, SSE_share=sse / total if total else 0.))
    starts = np.cumsum([0] + [len(a) for a in frames[:-1]])
    per_frame = np.add.reduceat(np.sum(err * err, axis=1), starts)
    worst = (len(frames) + 99) // 100  # six on each 512-frame split
    share = np.sort(per_frame)[-worst:].sum() / total if total else 0.
    report = dict(identity=meta, pred_sha256=sha256(path), n_frames=len(frames), n_atoms=n,
                  overall=overall, norm_bins=bins, frame_pooling=dict(worst1pct_frames=worst, worst1pct_SSE_share=share))
    if by_element:
        # Group once by atomic number, not by the model's local species order.
        numbers = np.concatenate([atoms.numbers for atoms in frames])
        order = np.argsort(numbers, kind='stable')
        counts = np.bincount(numbers)
        offsets = np.cumsum(counts)
        elements = {}
        for z in np.flatnonzero(counts):
            indices = order[offsets[z] - counts[z]:offsets[z]]
            elements[chemical_symbols[z]] = dict(Z=int(z), **statistics(ref[indices], err[indices]))
        report['by_element'] = elements
    return report


def mace(args, frames, out):
    import loupmd
    from loupmd import models
    from loupmd.export.bundle import read_bundle

    label = models.find(args.mace, head=args.head)
    expected = label.checkpoint.sha256 if label else args.mace
    if not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('expected a LoupMD model label or source checkpoint SHA-256')
    owners = [0] * len(frames)
    if args.cohorts:
        path, policy, dataset = args.cohorts
        plan = json.loads(Path(path).read_text())[policy]
        if len(plan['cohorts']) != len(args.bundles):
            raise ValueError('supply exactly one bundle per cohort, in plan order')
        owners = plan['frame_cohort'][dataset]
        print(f'# cohort_plan_sha256={sha256(Path(path))}\n# policy={policy}\n# dataset={dataset}', file=out)
    elif len(args.bundles) != 1:
        raise ValueError('multiple bundles require --cohorts')
    if len(owners) != len(frames) or any(type(c) is not int or not 0 <= c < len(args.bundles) for c in owners):
        raise ValueError('invalid or incomplete cohort assignment')
    predictions = [None] * len(frames)
    hashes = []
    for c, path in enumerate(args.bundles):
        meta = read_bundle(path)[0]
        if (meta.get('arch'), meta.get('head'), meta.get('model_sha256')) != ('generic', args.head, expected):
            raise ValueError(f'{path}: wrong MACE architecture, head or source checkpoint')
        ff = loupmd.load(path, head=args.head)
        if args.cohorts and set(plan['cohorts'][c]['elements']) != set(ff.elements):
            raise ValueError(f'{path}: elements do not match cohort {c}')
        hashes.append(ff.sha256)
        for i, atoms in enumerate(frames):
            if owners[i] != c:
                continue
            _, predictions[i], _ = ff.evaluate(atoms, stress=True, skin=.5)
        del ff
    digest = hashlib.sha256(''.join(hashes).encode()).hexdigest() if args.cohorts else hashes[0]
    print(f'# model={args.mace}\n# ckpt_sha256={digest}\n# source=loupmd', file=out)
    print(COLUMNS, file=out)
    rows = csv.writer(out, lineterminator='\n')
    for i, (atoms, pred) in enumerate(zip(frames, predictions)):
        ref = atoms.get_forces(apply_constraint=False)
        for j, z in enumerate(atoms.numbers):
            rows.writerow((i, j, z, *ref[j], *pred[j]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('xyz', type=Path)
    parser.add_argument('csv', type=Path, help='existing predictions, or destination when producing them')
    parser.add_argument('--head')
    parser.add_argument('--by-element', action='store_true', help='also score each chemical element separately')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--loup-f', type=Path, metavar='CHECKPOINT')
    source.add_argument('--mace', metavar='LABEL', help='LoupMD model label or source checkpoint SHA-256')
    parser.add_argument('--bundles', nargs='+', type=Path, metavar='BUNDLE')
    parser.add_argument('--cohorts', nargs=3, metavar=('PLAN', 'POLICY', 'DATASET'))
    parser.add_argument('--sha256', help='require this checkpoint or bundle-set SHA-256 (CSV ckpt_sha256)')
    a = parser.parse_args()
    if bool(a.mace) != bool(a.bundles) or (a.cohorts and not a.mace):
        parser.error('use --mace and --bundles together, optionally with --cohorts')
    frames = list(iread(a.xyz, format='extxyz', properties_parser=properties))
    if not frames or not all(map(len, frames)):
        parser.error('empty validation data or frame')
    digest = sha256(a.xyz)
    if not (a.loup_f or a.mace):
        report = json.dumps(score(a.csv, frames, digest, a.head, a.sha256, by_element=a.by_element),
                            indent=2, allow_nan=False)
    else:
        if not a.head or not re.fullmatch(r'\S+', a.head):
            parser.error('prediction requires --head NAME')
        inputs = [a.xyz, a.loup_f, *(a.bundles or [])]
        if a.cohorts:
            inputs.append(Path(a.cohorts[0]))
        if a.csv.resolve() in {p.resolve() for p in inputs if p}:
            parser.error('output would overwrite an input')
        with tempfile.TemporaryDirectory(dir=a.csv.parent) as tmp:
            path = Path(tmp) / 'forces.csv'
            with path.open('w') as f:
                print(f'# xyz_sha256={digest}\n# head={a.head}', file=f)
                if a.loup_f:
                    print(f'# model=loup-f-ema\n# source=native-trainer\n# ckpt_sha256={sha256(a.loup_f)}', file=f)
                    f.flush()
                    exe = Path(__file__).parent / 'bin' / 'loup_f_forces'
                    subprocess.run([exe, a.loup_f, a.head, a.xyz], stdout=f, check=True)
                else:
                    mace(a, frames, f)
            report = json.dumps(score(path, frames, digest, a.head, a.sha256, by_element=a.by_element),
                                indent=2, allow_nan=False)
            path.replace(a.csv)
    print(report)


if __name__ == '__main__':
    main()
