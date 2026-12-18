#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze rotation MD inputs, then reconcile raw native logs. CPU only; never launches MD."""

import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
from statistics import median
import struct


CELLS = {
    'sto': ('loup-f-experts/exp1/sto-40.xyz', 40,
            'c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451'),
    'si': ('loup-f-tensor/sy1/panel/Si12O4.xyz', 16,
           'aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf'),
}
PREFIX = 722731
MIXER = 128 * 80
RICH = PREFIX + 83 * 16 * 34 + MIXER
LIMIT = .02


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')


def payload(path, rich, initial):
    """The last two arrays are live and EMA. Compare the entire shared prefix, not headers."""
    version, count = (44, RICH) if rich else (42, PREFIX)
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = len(data) - 16 * count
        require(data[:12] == struct.pack('<8sI', f'LOUPFV{version}'.encode(), version)
                and offset > 12 and struct.unpack_from('<I', data, offset - 4)[0] == count, path)
        prefix = []
        for start in (offset, offset + 8 * count):
            with memoryview(data)[start:start + 8 * count].cast('d') as weights:
                require(all(map(math.isfinite, weights)), f'Nonfinite {path}')
                prefix.append(hashlib.sha256(weights[:PREFIX]).hexdigest())
                if rich:
                    require(any(weights[PREFIX:-MIXER]) and any(weights[-MIXER:]) != initial,
                            f'Wrong role/mixer activation {path}')
                    mixer_max = max(map(abs, weights[-MIXER:]))
                if not initial:
                    require(any(weights[PREFIX-964:PREFIX-960]), f'Inactive site joint {path}')
        return dict(prefix=prefix, ema_mixer_max=mixer_max if rich else None)


def markers(rich):
    return ('[S1] Site joint=1', '[S1] Angular transport=0', f'[S1] ACE backbone={int(rich)}',
            '[S2] Bond joint=0', '[S2] Scalar joint=0')


def prepare(args):
    root = args.root.resolve()
    epochs = args.epochs
    report = root / 'results' / f'rotate_e{epochs}.json'
    inputs = {}

    def verify(path, expected):
        if str(path) not in inputs:
            inputs[str(path)] = digest(path)
        require(inputs[str(path)] == expected, f'Hash mismatch {path}')

    verify(report, args.report_sha)
    verify(args.md.resolve(), args.md_sha)
    signed_report = json.loads(report.read_text())
    require(signed_report['epochs'] == epochs and signed_report['root'] == str(root)
            and signed_report['backbone'] == (args.winner or 'both')
            and signed_report['build']['pin'] == args.pin, 'Wrong campaign')
    verify(root / 'prepared.json', signed_report['prepared'])
    verify(report.with_suffix('.csv'), signed_report['table_sha256'])
    fits = signed_report['fits']
    for filename, _, expected in CELLS.values():
        verify(root.parent / filename, expected)
    require((epochs == 24) == (args.winner is None), 'Only E72 takes --winner R or B')
    arms = [kind + draw for kind in (args.winner or 'RB') for draw in 'FT']
    records = {}
    for seed in (42, 43, 44):
        g = root.parent / 'loup-f3r-curated-e24' / 'runs' / f'G-{seed}' / 'epoch-0.loupf'
        control = payload(g, False, True)
        for arm in arms:
            name = f'{arm}-{seed}'
            folder = root / 'runs' / name
            signed = fits[name]
            verify(folder / 'fit.json', signed['fit_sha256'])
            fit = json.loads((folder / 'fit.json').read_text())
            for key in ('command.json', 'plan.json', 'train.log', 'epoch-0.loupf',
                        f'epoch-{epochs}.loupf', 'final.loupf'):
                verify(folder / key, fit['files'][key])
            plan = json.loads((folder / 'plan.json').read_text())
            cmd = json.loads((folder / 'command.json').read_text())
            rich = arm[0] == 'B'
            require(plan == signed['plan'] and plan['md'] == args.pin and plan['arm'] == arm
                    and plan['seed'] == seed and cmd == signed['command'], f'Wrong plan {name}')
            verify(g, plan['initial_G'])
            expected = {'--seed': seed, '--epochs': epochs, '--batch': 256, '--epoch-samples': 1048576,
                        '--parent-period': 24, '--parent-anchor': 1474560, '--load-ckpt': g,
                        '--parent-draw': 'base' if arm[1] == 'F' else 'rotate'}
            for flag, value in expected.items():
                require(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1] == str(value), f'{name} {flag}')
            ace = cmd[cmd.index('--ace-backbone')+1] if '--ace-backbone' in cmd else '0'
            require(ace == str(int(rich)), f'Wrong backbone {name}')
            text = (folder / 'train.log').read_text()
            work = f'[Work] epoch={epochs} updates={epochs*4096} structures={epochs*1048576} '
            require(work in text and all(k in text for k in markers(rich)), f'Wrong training path {name}')
            require(fit['files']['epoch-0.loupf'] == signed['initial'] and
                    fit['files'][f'epoch-{epochs}.loupf'] == fit['files']['final.loupf'] ==
                    fit['final'] == signed['final'], f'Wrong epoch {name}')
            initial = payload(folder / 'epoch-0.loupf', rich, True)
            terminal = payload(folder / 'final.loupf', rich, False)
            require(initial['prefix'] == control['prefix'] == signed['init']['prefix']
                    and terminal['prefix'] == signed['terminal']['prefix']
                    and all(a != b for a, b in zip(initial['prefix'], terminal['prefix'])), name)
            if arm[1] == 'T':
                require(records[f'{arm[0]}F-{seed}']['initial'] == signed['initial'], f'Unpaired {name}')
            records[name] = dict(initial=signed['initial'], final=signed['final'], **terminal)
    args.out.mkdir()
    save(args.out / 'manifest.json', dict(root=str(root), epochs=epochs, pin=args.pin,
         md=str(args.md.resolve()), inputs=inputs, fits=records, auditor=digest(Path(__file__))))


def fields(line):
    return dict(word.split('=', 1) for word in line.split() if '=' in word)


def banner(lines, checkpoint, rich, n):
    version = 44 if rich else 42
    require(lines[0].startswith(f'LOUPFV{version} EMA {checkpoint} '), lines[0])
    header = fields(lines[0])
    require(all(header.get(k) == v for k, v in dict(head='matpes', N=str(n), S='83',
            frame='0', graph='1').items()) and set(markers(rich)) <= set(lines), lines[0])


def control(path, checkpoint, rich, n, status):
    lines = path.read_text().splitlines()
    if path.name == 'contact.log':
        require(fields(lines.pop(0))['target_A'] == '0.8', path)
    banner(lines, checkpoint, rich, n)
    tests = [line for line in lines if line.endswith((' PASS', ' FAIL'))]
    require([line.split()[0] for line in tests] == ['vs_fp64', 'fp64_energy_FD', 'O3', 'O3']
            and {fields(line)['det'] for line in tests[2:]} == {'-1', '1'}, path)
    failures = [line for line in tests if line.endswith(' FAIL')]
    require(status == (2 if failures else 0), path)
    return dict(tests=tests, failures=failures)


def motion(path, checkpoint, rich, n, status):
    errors = []
    first = None
    max_rounding = max_temp = 0.
    with path.open() as f:
        header = []
        for line in f:
            if not line.startswith('nve step='):
                if not errors:
                    header.append(line.rstrip())
                continue
            if not errors:
                banner(header, checkpoint, rich, n)
            q = fields(line)
            i = len(errors)
            require(int(q['step']) == i and float(q['ps']) == i/1000, f'Step {i} {path}')
            de, temp, pe, ke, distance = (float(q[k]) for k in ('dE_meV_at', 'T_K', 'PE_eV', 'KE_eV', 'min_A'))
            require(all(map(math.isfinite, (de, temp, pe, ke, distance))), f'Nonfinite step {i} {path}')
            if not i:
                require(temp == 300 and de == 0, path)
                origin = pe + ke
            max_rounding = max(max_rounding, abs(de - (pe + ke - origin)*1000/n))
            max_temp = max(max_temp, temp)
            if first is None and abs(de) > LIMIT:
                first = i
            errors.append(de)
    require(len(errors) == 10001 and max_rounding < 1e-6, f'Incomplete or mismatched PE+KE {path}')
    summary = fields(line)
    peak = max(range(len(errors)), key=lambda i: abs(errors[i]))
    short = max(range(201), key=lambda i: abs(errors[i]))
    require(float(summary['max_abs_meV_at']) == abs(errors[peak]) and
            float(summary['final_meV_at']) == errors[-1] and
            (summary['gate10ps'], status) == (('PASS', 0) if first is None else ('FAIL', 2)), path)
    return dict(first=first, first_de=None if first is None else errors[first],
                peak200=errors[short], step200=short, peak=errors[peak], step=peak,
                final=errors[-1], median_abs=median(map(abs, errors)), max_temp=max_temp,
                sparse_peak=max(map(abs, errors[::250])), max_rounding=max_rounding)


def collect(out):
    data = json.loads((out / 'manifest.json').read_text())
    require(data['auditor'] == digest(Path(__file__)), 'Changed auditor')
    for filename, expected in data['inputs'].items():
        require(digest(Path(filename)) == expected, filename)
    starts = {}
    for name in data['fits']:
        ck = Path(data['root']) / 'runs' / name / 'final.loupf'
        for cell, (_, n, _) in CELLS.items():
            folder = out / name / cell
            attempts = (folder / 'status').read_text().splitlines()
            status = {k: int(v) for k, v in (line.split() for line in attempts)}
            require(len(attempts) == len(status) and list(status) in (
                ['check', 'contact'], ['check', 'contact', 'nve']), f'Wrong run sequence {folder}')
            starts[f'{name}/{cell}'] = row = {}
            for mode in ('check', 'contact'):
                row[mode] = control(folder / f'{mode}.log', ck, name.startswith('B'), n, status[mode])
            row['quarantined'] = any(row[key]['failures'] for key in ('check', 'contact'))
            if not row['check']['failures']:
                row['motion'] = motion(folder / 'nve.log', ck, name.startswith('B'), n, status['nve'])
            else:
                require('nve' not in status and not (folder / 'nve.log').exists(), folder)
    groups = {}
    for key, row in starts.items():
        arm, cell = key[:2], key.split('/')[1]
        groups.setdefault(f'{arm}/{cell}', []).append(row)
    summary = {}
    for key, rows in groups.items():
        peaks = [abs(r['motion']['peak']) for r in rows if 'motion' in r]
        summary[key] = dict(starts=len(rows), completed=len(peaks),
                            quarantined=sum(r['quarantined'] for r in rows),
                            passed=sum(peak <= LIMIT for peak in peaks),
                            median_peak=median(peaks) if peaks else None,
                            max_peak=max(peaks, default=None))
    save(out / 'physics.json', dict(manifest=digest(out / 'manifest.json'), starts=starts, summary=summary))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    freeze = sub.add_parser('prepare')
    freeze.add_argument('root', type=Path)
    freeze.add_argument('out', type=Path)
    freeze.add_argument('--epochs', type=int, choices=(24, 72), required=True)
    freeze.add_argument('--winner', choices=('R', 'B'))
    freeze.add_argument('--pin', required=True)
    freeze.add_argument('--report-sha', required=True)
    freeze.add_argument('--md', type=Path, required=True)
    freeze.add_argument('--md-sha', required=True)
    sub.add_parser('collect').add_argument('out', type=Path)
    args = cli.parse_args()
    if args.action == 'prepare':
        prepare(args)
    else:
        collect(args.out)


if __name__ == '__main__':
    main()
