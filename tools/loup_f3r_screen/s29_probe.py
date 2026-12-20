#!/usr/bin/env python3
"""One guarded native compatibility check per capability. Never launch an E24 fit."""
import json
import math
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

from s29_bridge import checked, digest


SEAL = '83ef82b79335f0d2f2e5c4e1cb5103427c75f630c2cf65c062e03c37d0dc14e6'
SLOTS = {
    '42': ('trillian', 'GPU-f84d5e4d-89e2-71a1-53b8-7dd5aa731afb, 595.99.02, 8.6'),
    '43': ('leeloo', 'GPU-6e9769e7-eabd-979d-6ebd-030c76235faf, 595.99.02, 8.9'),
}


def admit(root, seed, pins):
    docs = checked(root / 'prepared.json', SEAL)
    assert digest(root / 's29_bridge.cu') == docs['probe']
    assert digest(root / 's29_bridge.py') == docs['script']
    sample = docs['samples'][seed]
    for key in ('BT', 'MT', 'recipe'):
        assert digest(root / key / 'probe') == pins[key]
    for name, sha in sample['inputs'].items():
        assert digest(root / seed / name) == sha
    for a in sample['anchors'].values():
        assert digest(Path(a['zero'])) == a['sha256']
    return sample


def run(root, seed, pins):
    host, gpu = SLOTS[seed]
    assert platform.node().split('.')[0] == host
    assert subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version,compute_cap',
                                    '--format=csv,noheader,nounits'], text=True).strip() == gpu
    sample = admit(root, seed, pins)
    dest = root / seed
    out = dest / 'raw'
    out.mkdir()
    commands = []
    for arm, sides in [('BT', ('old', 'new')), ('MT', ('new', 'old'))]:
        anchor = sample['anchors'][arm]
        for side in sides:
            key = arm if side == 'old' else 'recipe'
            tag = f'{arm}-{side}'
            args = [str(root / key / 'probe'), anchor['zero'], f'raw/{tag}']
            print('QA', seed, args, flush=True)
            log = out / (tag + '.log')
            with log.open('xb') as f:
                subprocess.run(args, cwd=dest, stdout=f, stderr=subprocess.STDOUT, check=True)
            lines = log.read_text().splitlines()
            assert [v for v in lines if v.startswith('[Batch]')] == [sample['parsed']]
            assert [v.split()[1] for v in lines if v.startswith('[Step]')] == ['0','1','2','3']
            assert digest(out / (tag + '-0.zero')) == anchor['sha256']
            commands.append(args)
    receipt = {'host': host, 'device': gpu, 'commands': commands, 'pins': pins,
               'admission': SEAL, 'script': digest(Path(__file__)),
               'raw': {f.name: digest(f) for f in sorted(out.iterdir())}}
    path = dest / 'receipt.json'
    with path.open('x') as f:
        json.dump(receipt, f, indent=2)
    print('BRIDGE', seed, digest(path))


def compare(root, seed, arm, sample):
    import numpy as np
    base = Path(sample['anchors'][arm]['zero']).read_bytes()
    version, cfg, species, heads = struct.unpack_from('<4i', base, 8)
    assert (version, species, heads) == (44 if arm == 'BT' else 46, 83, 2)
    offset = 16 + cfg + 4 + 2 * (4 + 6 + 8) + 4 + 166 * 8 + (238 * 8 if version == 46 else 0)
    n, = struct.unpack_from('<i', base, offset)
    offset += 4
    assert len(base) == offset + 16 * n
    start = np.frombuffer(base, '<f8', 2 * n, offset).reshape(2, n)
    assert np.array_equal(start[0], start[1])
    directory = root / seed / 'raw'
    values = {}
    for side in ('old', 'new'):
        tag = f'{arm}-{side}'
        assert (directory / f'{tag}-0.zero').read_bytes() == base
        records = np.fromfile(directory / f'{tag}.bin', dtype=[('loss', '<f8'), ('grad', '<f4', n)])
        assert len(records) == 4
        updates = np.empty((4, 2, n))
        for i in range(4):
            raw = (directory / f'{tag}-{i}.step').read_bytes()
            assert len(raw) == len(base) and raw[:offset] == base[:offset]
            step = np.frombuffer(raw, '<f8', 2 * n, offset).reshape(2, n)
            np.subtract(step, start, out=updates[i])
        values[side] = (records['loss'], records['grad'].astype(float), updates[:, 0], updates[:, 1])
    def rms(x):
        return math.sqrt(float(np.mean(np.square(x))))
    result = {'parameters': n, 'losses': {k: a[0].tolist() for k, a in values.items()}}
    tests = []
    for name, a, b in zip(('loss', 'gradient', 'live_step', 'ema_step'), values['old'], values['new'], strict=True):
        assert np.isfinite(a).all() and np.isfinite(b).all()
        scale = rms(a[0])
        assert scale > 0
        old, new = (max(rms(x[0] - x[j]) for j in range(1, 4)) for x in (a, b))
        tol = 1e-5 * max(1., scale) if name == 'loss' else max(old, new) * 3
        if name == 'gradient':
            tol = max(tol, scale * 2e-5)
        d = b[0] - a[0]
        delta = rms(d)
        tests.append(delta <= tol)
        result[name] = dict(reference_rms=scale, old_noise_rms=old, new_noise_rms=new, rms=delta,
                            relative_rms=delta / scale, signed_mean=float(np.mean(d)),
                            max_abs=float(np.max(np.abs(d))), threshold=tol, passed=tests[-1])
    result['passed'] = all(tests)
    return result


def report(root, receipts):
    result = dict(admission=SEAL, scope='First T24 update only; direct native API, not trainer CLI or a refit', samples={})
    for seed, expected in zip(SLOTS, receipts, strict=True):
        fit = checked(root / seed / 'receipt.json', expected)
        assert fit['admission'] == SEAL and fit['script'] == digest(Path(__file__))
        assert (fit['host'], fit['device']) == SLOTS[seed]
        for name, value in fit['raw'].items():
            assert digest(root / seed / 'raw' / name) == value
        sample = admit(root, seed, fit['pins'])
        scores = {a: compare(root, seed, a, sample) for a in ('BT', 'MT')}
        result['samples'][seed] = dict(receipt=expected, fit=fit, scores=scores)
    result['passed'] = all(r['passed'] for s in result['samples'].values() for r in s['scores'].values())
    path = root / 'bridge.json'
    with path.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print('REPORT', result['passed'], digest(path))


if __name__ == '__main__':
    assert __debug__
    root = Path(__file__).resolve().parent
    if sys.argv[1] == 'report':
        report(root, sys.argv[2:])
    else:
        assert sys.argv[1] == 'run'
        run(root, sys.argv[2], dict(zip(('BT', 'MT', 'recipe'), sys.argv[3:], strict=True)))
