#!/usr/bin/env python3
"""CPU admission for a default-objective release bridge, not an E24 fit."""
import csv
import hashlib
import json
import os
import struct
import subprocess
import sys
import tarfile
from pathlib import Path


PROOF = 'c452fdd243c3c8a7a89e182a4a86b2d296d940f1103c810d265804ec077b0071'
M5 = 'cf9e3c0c78883fbf68079a4d7107e57500901b1b7148a6bb4cc48c2d79e3c7a4'
CONTROLS = {
    'BT': ('rotate', '02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5', 44),
    'MT': ('mt', '98ad127eaf5490a487b411ec54611456c0de78321f14c9eba59ef510be0c8b23', 46),
}
RECIPE = '1c10e9fae67cb036cbacb5829ed4df9b593eeb38'
RECIPE_SUMS = 'a6fc10b12dbafe29f4ac8bdb7f73f26c8004d686d46841c3156b247d8fe2fe4c'
QA = '14daad563c390ecc8f378ba0a54bbd186f6a0a7347da4514cd538795cb432afb'
MAT = 315276
SEEDS = (42, 43)  # one original T draw per compute capability
HEADS = ('matpes', 'omat24')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked(path, expected):
    assert digest(path) == expected, path
    return json.loads(path.read_bytes())


def frame_weight(frame):
    values = [float(t[7:]) for t in frame.split(b'\n', 2)[1].split() if t.startswith(b'weight=')]
    assert len(values) <= 1
    return values[0] if values else 1.  # extXYZ omits the default on some protected rows


def batch_rows(root, orders):
    """Materialize only the selected source bytes. Never sort or deduplicate the output."""
    data = root.parent / 'loup-f3r-scale-v1'
    files = checked(data / 'manifest.json', M5)['files']
    wanted = {i for order in orders.values() for i in order}
    rows = {}
    for name in ('matpes.xyz', 'ordinary.xyz', 'add3.xyz', 'add5.xyz', 'protected.xyz', 'index.csv'):
        assert digest(data / name) == files[name]['sha256'], name
    assert files['matpes.xyz']['frames'] == MAT
    with (data / 'matpes.xyz').open('rb') as f:
        for i in range(MAT):
            size = f.readline()
            lines = int(size) + 1
            if i in wanted:
                rows[i] = size + b''.join(f.readline() for _ in range(lines))
            else:
                for _ in range(lines):
                    f.readline()
        assert not f.read(1)
    with (data / 'index.csv').open('rb') as f:
        columns = f.readline().decode().strip().split(',')
        for i, line in enumerate(f, MAT):
            if i not in wanted:
                continue
            rec = dict(zip(columns, next(csv.reader([line.decode()])), strict=True))
            assert int(rec['frame']) == i - MAT
            assert rec['file'] in ('ordinary.xyz', 'add3.xyz', 'add5.xyz', 'protected.xyz')
            with (data / rec['file']).open('rb') as source:
                source.seek(int(rec['byte_offset']))
                b = source.read(int(rec['bytes']))
            assert hashlib.sha256(b).hexdigest() == rec['frame_sha256']
            tokens = b.split(b'\n', 2)[1].split()
            assert b'sid=' + rec['uid'].encode() in tokens
            assert frame_weight(b) == float(rec['weight']) > 0
            rows[i] = b
        assert i == 4_999_999
    assert wanted == rows.keys()
    return rows


def anchors(base, controls, seed):
    out = {}
    shared = None
    for arm, (prefix, _, version) in CONTROLS.items():
        name = f'{arm}-{seed}'
        fit = controls[arm]['fits'][name]
        plan = fit['plan']
        assert plan['mode'] == 'T' and plan['seed'] == seed and plan['epochs'] == 24
        assert plan['proof'] == PROOF and plan['release'] == M5
        path = base / f'loup-f3r-{prefix}-e24' / 'runs' / name / 'epoch-0.loupf'
        assert digest(path) == fit['initial']
        raw = path.read_bytes()
        v, length, species, heads = struct.unpack_from('<4i', raw, 8)
        assert raw[:8] == f'LOUPFV{version}'.encode() and (v, species, heads) == (version, 83, 2)
        z = struct.unpack_from('<83i', raw, 24)
        assert len(set(z)) == 83 and 1 <= min(z) <= max(z) <= 89
        start = 16 + length
        names = struct.pack('<ii6sdi6sdi', 2, 6, b'matpes', 1., 6, b'omat24', 1., 166)
        assert raw.startswith(names, start)
        meta = z, raw[start:start + len(names) + 166 * 8]
        if shared is not None:
            assert meta == shared
        shared = meta
        out[arm] = {'zero': str(path), 'sha256': fit['initial'], 'pin': plan['md'],
                    'trainer': plan['binaries']['loup_f_train']}
    return z, out


def cpu_build(root, key, src, expected):
    assert digest(src / 'sha256sums') == expected
    sums = {name: h for h, name in (line.split(maxsplit=1) for line in (src / 'sha256sums').read_text().splitlines())}
    assert digest(src / 'source.tar') == sums['source.tar']
    out = root / key
    out.mkdir()
    with tarfile.open(src / 'source.tar') as tar:
        tar.extractall(out, members=(m for m in tar if m.name.startswith(('tools/loup_f_gate0/', 'tools/loup_f_gate1/'))), filter='data')
    cmd = ['g++', '-O2', '-std=c++17', '-pthread', '-D__host__=', '-D__device__=',
           '-D__forceinline__=inline', '-x', 'c++', f'-I{key}/tools/loup_f_gate1',
           's29_bridge.cu', '-o', f'{key}/reader']
    subprocess.run(cmd, check=True, cwd=root)
    return dict(package=str(src), manifest=expected, archive=sums['source.tar'], compile=cmd,
                reader=digest(out / 'reader'))


def main(root):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert not (root / 'prepared.json').exists()
    base = root.parent
    proof = base / 'loup-f3r-rotate-proof'
    manifest = checked(proof / 'proof.json', PROOF)
    controls = {arm: checked(base / f'loup-f3r-{tag}-e24/results/{tag}_e24.json', pin)
                for arm, (tag, pin, _) in CONTROLS.items()}
    recipe = base / 'loup-f3r-kernel/recipe'
    checked(recipe / 'qa/receipt.json', QA)
    orders = {}
    for seed in SEEDS:
        path = proof / f'T-{seed}.bin'
        assert digest(path) == manifest['orders'][path.name]
        with path.open('rb') as f:
            orders[seed] = struct.unpack('<256I', f.read(1024))
    rows = batch_rows(root, orders)
    builds = {arm: cpu_build(root, arm, Path(doc['build']['package']), doc['build']['sha256sums'])
              for arm, doc in controls.items()}
    builds['recipe'] = cpu_build(root, 'recipe', recipe, RECIPE_SUMS)
    samples = {}
    for seed, order in orders.items():
        dest = root / str(seed)
        dest.mkdir()
        z, origins = anchors(base, controls, seed)
        (dest / 'vocab.txt').write_text(' '.join(map(str, z)) + '\n')
        weights = [frame_weight(rows[i]) for i in order]
        (dest / 'order.txt').write_text(''.join(f'{i} {w}\n' for i, w in zip(order, weights, strict=True)))
        for h, head in enumerate(HEADS):
            with (dest / f'{head}.xyz').open('xb') as f:
                for i in order:
                    if (i >= MAT) == h:
                        f.write(rows[i])
        inputs = {p.name: digest(p) for p in sorted(dest.iterdir())}
        parsed = [subprocess.check_output([root / key / 'reader'], cwd=dest, text=True).strip() for key in builds]
        assert len(set(parsed)) == 1
        n = sum(i < MAT for i in order)
        sites = sum(int(rows[i].partition(b'\n')[0]) for i in order)
        fnv = 14695981039346656037
        for i in order:
            fnv = ((fnv ^ i) * 1099511628211) & ((1 << 64) - 1)
        assert parsed[0] == f'[Batch] {n} {256-n} {sites} {fnv:x}'
        samples[seed] = dict(inputs=inputs, anchors=origins, parsed=parsed[0], nonunit=sum(w != 1 for w in weights),
                             stream_sha256=manifest['orders'][f'T-{seed}.bin'],
                             interleaved_sha256=hashlib.sha256(b''.join(rows[i] for i in order)).hexdigest())
        print(seed, parsed[0], flush=True)
    output = root / 'prepared.json'
    output.write_text(json.dumps(dict(scope='CPU first-batch admission only', release=M5, proof=PROOF,
                                      recipe=RECIPE, native_qa=QA, builds=builds, samples=samples,
                                      script=digest(Path(__file__)), probe=digest(root / 's29_bridge.cu')), indent=2) + '\n')
    print('PREPARED', digest(output))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
