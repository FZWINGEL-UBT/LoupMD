# SPDX-License-Identifier: GPL-2.0-only
"""Immutable V49 inputs. No smoke command consumes the internal 2048 monitor.

OMat24 (Barroso-Luque et al., arXiv:2410.12771); FACTO reconstruction
(arXiv:2611.03276v2). These are local signed TRAIN artifacts, not downloads.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import ceiling as c
from ceiling import require
import f4_audit as audit
import f4_loader as loader

ROOT = c.HOME/'loup-f4-screen-v1'
FACTO = c.HOME/'loup-f3r-facto-run-v1'
SAMPLE = c.HOME/'loup-f3r-medium-e24'
COHORT = '88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84'
ORDERS = '79446748f68fc0da68e95bfe65872e0a5a09640ee98d28b613d336e111a63fc0'
CEILING = '28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760'
F_REPORT = '45e8188bdba454a027edb2ebd055f2f90133c321a5779c547cb9dac57565a22d'
F_RUNTIME = '1b2d92d4b0cc527be085dd06b29a534f209a59bfaa47fe1ce6f02e0f30d45a7c'
SHARED = 'eaf12ff1dd034604cb1b381a2f3441b4dada8a4c03068199b7b7f0c3f73c8efe'
MIXED = '75688fe43f214b7770f5da9a1b891b27b9134a0b4f0316b2f2a65575e7e10cd3'
HEADS = ('matpes', 'omat24')
HOSTS = {'42': 'trillian', '43': 'leto', '44': 'leeloo'}
ORDER = {'42': 'ABCDEFGH', '43': 'HGFEDCBA', '44': 'EFGHABCD'}
MIX = 'F4G-mixed-42'
RESUME = 'F4G-resume-42'
INVALID = c.HOME/'loup-f4-screen-invalid-95acd5efa01a'
INVALIDATION = 'ca96c0d1b0c3683b1a58ee83a2a5d528378d90aac18ad527d6992901e13ae642'


def name(arm, seed):
    return f'F4{arm}-C-16384-{seed}'


def roster(group):
    if group == 'first':
        return [name('G', 42)]
    if group == 'rest':
        return [name(a, 42) for a in 'ABCDEFH']+[MIX, RESUME]
    return [name(a, group) for a in ORDER[group]]


def sources(tree, sums):
    require(len(tree) == 40 and all(v in '0123456789abcdef' for v in tree), 'Need the full source tree ID')
    pkg, files = loader.bundle(sums, loader.KERNEL/('v49-'+tree[:12]))
    proof = c.read(pkg/'provenance.json', files['provenance.json'])
    require(proof['tree'] == tree and proof['source_sha256'] == files['source.tar'] and
            re.fullmatch('[a-f0-9]{40}', proof['base']) and proof['files'] and all(
                re.fullmatch('[a-f0-9]{64}', d) and files[f'src86/{k}'] == files[f'src89/{k}'] == d
                for k, d in proof['files'].items()), 'Release does not bind both builds to the input tree')
    c.pinned(pkg/'source.tar', files['source.tar'])
    bins = {sm: {Path(k).name: v for k, v in loader.binaries(sm, files).items()} for sm in ('86', '89')}
    return dict(tree=tree, source=files['source.tar'], package=str(pkg), sums=sums, binaries=bins,
                base=proof['base'], provenance=files['provenance.json'])


def anchors():
    old = c.read(c.ROOT/'results/ceiling.json', CEILING)
    order = c.read(c.ROOT/'orders.json', ORDERS)
    m = c.read(c.DATA/'manifest.json', COHORT)
    require(m['protocol'] == 'T-ceiling-v1' and m['head'] == 'omat24' and m['frame_weight'] == 1 and
            len(set(m['species'])) == len(m['species']) == 77 and {8, 14, 22, 38} <= set(m['species']), 'Wrong TRAIN panel')
    refs, headers = {}, {}
    for seed in ORDER:
        key = '16384-'+seed
        folder = c.ROOT/'anchors'/key
        require(order[key] == c.draws(audit.N, int(seed)), 'Wrong order')
        refs[key] = old['anchors'][key]
        for file, digest in refs[key].items():
            c.pinned(folder/file, digest)
        executable = json.loads((folder/'command.json').read_text())[0]
        sm = Path(executable).parents[3].name.removeprefix('src')
        require(sm in ('86', '89'), 'Unrecognized V42 build')
        headers[seed], _ = c.load_anchor(folder, audit.N, int(seed), sm, m)
    require(len({h['e0'] for h in headers.values()}) == 1, 'E0 not shared')
    return refs, headers, order, m


def controls(p):
    """Full admission only. Replay each corrected signed FACTO-C fit, not a held historical try."""
    m = c.dataset(COHORT)
    orders = c.read(FACTO/'orders.json', ORDERS)
    report = c.read(FACTO/'results/facto.json', F_REPORT)
    runtime = c.read(FACTO/'results/runtime.json', F_RUNTIME)
    old = c.read(FACTO/'prepared.json', report['prepared'])
    require(runtime['report'] == F_REPORT and runtime['prepared'] == report['prepared'] and
            runtime['fits'] == report['fits'] and runtime['loader'] == loader.QA_LOADER and
            old['orders'] == ORDERS and old['data'] == COHORT and old['species'] == p['species'] == m['species'],
            'Unsigned FACTO inputs')
    refs = {}
    for seed, host in HOSTS.items():
        key = '16384-'+seed
        group = runtime['groups'][key]
        evidence = FACTO/'runtime'/key
        c.pinned(evidence/'guard.log', group['guard'])
        lines = c.pinned(evidence/'sums', group['sums']).read_text().splitlines()
        require([line.split()[0] for line in lines] == [group['guard'], report['fits']['F-C-'+key],
                report['fits']['F-P-'+key]], 'Wrong reference guard receipts')
        identity = 'F-C-'+key
        root = FACTO/'runs'/identity
        ref = c.read(root/'fit.json', report['fits'][identity])
        require(ref['host'] == group['host'] == host and ref['name'] == identity and ref['recipe'] == 'C' and
                ref['prepared'] == runtime['prepared'] and ref['anchor'] == p['anchors'][key]['anchor.loupf'] and
                ref['files']['epoch-32.loupf'] == ref['files']['final.loupf'], 'Wrong reference')
        for file, digest in ref['files'].items():
            c.pinned(root/file, digest)
        cmd = c.commands(audit.N, int(seed), ref['sm'], 'F', 'C', pkg=c.HOME/'loup-f3r-kernel/facto48')
        require(cmd == json.loads((root/'commands.json').read_text()), 'Changed FACTO invocation')
        require(c.audit(root, p['headers'][seed], None, audit.N, int(seed), 'F', 'C', old, m, orders[key]) ==
                (ref['header'], ref['curve']), 'Historical F-C replay failed')
        refs[seed] = {k: ref[k] for k in ('host', 'gpu', 'sm', 'curve')}
    return refs


def fixtures(sites, create):
    """One exact first producer pack for legacy replay and one odd-sized TRAIN row for tools."""
    odd = next(i for i, n in enumerate(sites) if n % 2)
    files = {}
    with (c.DATA/'fit-16384.xyz').open('rb') as src:
        for i in range(max(odd+1, 32)):
            start = src.tell()
            require(int(src.readline()) == sites[i], 'TRAIN fixture mismatch')
            for _ in range(sites[i]+1):
                require(src.readline(), 'Truncated TRAIN fixture')
            if i == 31:
                pack_end = src.tell()
            if i == odd:
                odd_start, odd_end = start, src.tell()
        for key, start, end in (('odd.xyz', odd_start, odd_end), ('pack32.xyz', 0, pack_end)):
            src.seek(start)
            rows = src.read(end-start)
            target = ROOT/'mixed'/key
            if create:
                with target.open('xb') as f:
                    f.write(rows)
            files[key] = hashlib.sha256(rows).hexdigest()
            c.pinned(target, files[key])
    return files


def legacy():
    report = c.read(FACTO/'results/facto.json', F_REPORT)
    runtime = c.read(FACTO/'results/runtime.json', F_RUNTIME)
    name = 'F-C-16384-42'
    require(runtime['report'] == F_REPORT and runtime['fits'] == report['fits'], 'Unsigned legacy control')
    folder = FACTO/'runs'/name
    ref = c.read(folder/'fit.json', report['fits'][name])
    for key in ('final.loupf', 'E32-fit.csv'):
        c.pinned(folder/key, ref['files'][key])
    return folder, ref


def replay(p, device, folder, run):
    """Same 32-frame FP32 packing. Compare model predictions, never compute an accuracy score."""
    old, fit = legacy()
    sm = device['sm']
    params = [str(old/'final.loupf'), 'omat24', str(ROOT/'mixed/pack32.xyz')]
    commands = {'current': [str(Path(p['build']['package'])/('src'+sm)/c.GATE/'loup_f_forces'), *params]}
    if device['host'] == 'trillian':
        require(device['gpu'] == fit['gpu'], 'Changed historical fixture GPU')
        prior = old/'E32-fit.csv'
    else:
        commands['legacy'] = [str(legacy_src(sm)/c.GATE/'loup_f_forces'), *params]
        prior = folder/'legacy.csv'
    if run:
        for tag, argv in commands.items():
            c.execute(folder, argv, tag+'.csv')
        c.save(folder/'legacy.json', commands)
    require(read_json(folder/'legacy.json') == commands, 'Legacy fixture command changed')
    count, total, peak = 0, 0., 0.
    with prior.open() as a, (folder/'current.csv').open() as b:
        require(next(a) == next(b) == '# zbl=4\n' and next(a) == next(b) ==
                'frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz\n', 'Changed producer header')
        ref = csv.reader(a)
        for row in csv.reader(b):
            before = next(ref, [])
            require(len(before) == len(row) == 9 and before[:6] == row[:6], 'Changed labels or packing')
            for expected, actual in zip(before[6:], row[6:]):
                delta = float(actual)-float(expected)
                total += delta*delta
                peak = max(peak, abs(delta))
                count += 1
        tail = next(ref, None)
        require((tail is None if 'legacy' in commands else tail and tail[0] == '32') and count > 0,
                'Wrong V48 pack length')
    rms = math.sqrt(total/count)
    stats = dict(rms=rms, peak=peak, components=count, mode='paired' if 'legacy' in commands else 'historical')
    if run:
        print('V48 parity', stats, flush=True)
        c.save(folder/'parity.json', stats)
    require(read_json(folder/'parity.json') == stats and rms <= 1e-6 and peak <= 1e-4, 'V48 FP32 parity hold')


def read_json(path):
    return json.loads(path.read_text())


def legacy_src(sm):
    return c.HOME/'loup-f3r-kernel/facto48'/('src'+sm)


def mixed(create):
    """Retain literal first 256 TRAIN rows per source. Never copy a frame between heads."""
    sample = c.read(SAMPLE/'sample.json', MIXED)
    atoms, files = [], {}
    for head in HEADS:
        key = head+'.xyz'
        source = c.pinned(SAMPLE/'smoke'/key, sample['files'][key]['sha256'])
        with source.open('rb') as f:
            for _ in range(256):
                n = int(f.readline())
                require(n > 0, 'Empty TRAIN row')
                for _ in range(n+1):
                    require(f.readline(), 'Truncated TRAIN row')
                atoms.append(n)
            count = f.tell()
            f.seek(0)
            rows = f.read(count)
        target = ROOT/'mixed'/key
        if create:
            with target.open('xb') as f:
                f.write(rows)
        files[key] = hashlib.sha256(rows).hexdigest()
        c.pinned(target, files[key])
    return atoms, files


def withdrawn():
    """Only for verifying rejection. Never use as an initializer or numerical control."""
    record = c.read(INVALID/'INVALID.json', INVALIDATION)
    require(record['decision'] == 'INVALID', 'Missing V49 quarantine')
    path = c.pinned(INVALID/'smoke'/MIX/'final.loupf', record['rejection_fixture_sha256'])
    try:
        audit.model(path, 'G', None, HEADS)
    except ValueError as exc:
        if str(exc) != 'Wrong V49 variant or spline revision':
            raise
        return path
    raise ValueError('The CPU verifier accepted a withdrawn V49 model')


def plans(create=False):
    c.pinned(Path(c.__file__), SHARED)
    c.pinned(c.GUARD, c.GUARD_SHA)
    withdrawn()
    refs, headers, order, m = anchors()
    sites = [int(row['sites']) for row in c.panel(m, 'fit-16384')]
    prefix = audit.permutation(audit.N)
    require(c.fnv(prefix) == order['16384-42'][0], 'Smoke not an actual first-epoch prefix')
    atoms, files = mixed(create)
    files.update(fixtures(sites, create))
    def smoke(ids, counts, steps):
        indices = ids[:steps*audit.BATCH]
        return dict(pool=len(counts), updates=steps, draw=c.fnv(indices), atoms=sum(counts[i] for i in indices))
    small = audit.permutation(len(atoms))
    return dict(anchors=refs, headers=headers, orders=ORDERS, species=m['species'], data=COHORT,
                invalidation=INVALIDATION, tag_base=audit.TAG_BASE,
                mixed=files, mixed_source=MIXED, single=smoke(prefix, sites, 40), fresh=smoke(small, atoms, 4),
                resume=smoke(small, atoms, 1), guard=c.GUARD_SHA, shared=SHARED, order=ORDER, hosts=HOSTS)


def command(p, sm, identity, study):
    seed = int(identity[-2:])
    arm = identity[2]
    cmd = c.commands(audit.N, seed, sm, 'F', 'C', pkg=Path(p['build']['package']))
    train = cmd['train']
    i = train.index('--facto-s')
    train[i:i+2] = ['--f4', arm]
    if study:
        return cmd
    i = train.index('--valid-head')
    del train[i:i+2]
    steps = 40
    if identity in (MIX, RESUME):
        steps = 4 if identity == MIX else 1
        i = train.index('--train-head')
        train[i:i+2] = [v for head in HEADS for v in ('--train-head', f'{head}={ROOT}/mixed/{head}.xyz')]
        i = train.index('--load-ckpt')
        if identity == MIX:
            del train[i:i+2]
        else:
            train[i+1] = str(ROOT/'smoke'/MIX/'final.loupf')
            j = train.index('--f4')
            del train[j:j+2]
    for flag in ('--epochs', '--eval-every', '--save-epoch'):
        train[train.index(flag)+1] = '1'
    return dict(train=train+['--epoch-samples', str(steps*audit.BATCH)])


def probes(p, device, run=False):
    """V49 off-path rejection before any update. Never edit a trained artifact in place."""
    folder = ROOT/'smoke'/'probes'
    sm = device['sm']
    train = command(p, sm, RESUME, False)['train']
    original = ROOT/'smoke'/MIX/'final.loupf'
    payload = bytearray(original.read_bytes())
    cases = {'truncated': (None, 'truncated weights'),
             'tag': (16+2644, 'invalid Cavity architecture'),
             'variant': (16+2640, 'invalid Cavity architecture'),
             'switch': (None, 'Cavity requires unfrozen V42'),
             'withdrawn': (None, 'invalid Cavity architecture')}
    if run:
        folder.mkdir()
        c.execute(folder, [train[0], '--selftest'], 'selftest.log')
    commands = {}
    for key, (offset, reason) in cases.items():
        cmd = train.copy()
        if key == 'withdrawn':
            cmd[cmd.index('--load-ckpt')+1] = str(withdrawn())
        elif key != 'switch':
            f = folder/(key+'.loupf')
            if offset is not None:
                # Swap just the variant or just its redundant tag. Both represent G in the original.
                require(payload[offset] == 7, 'Wrong G payload')
                payload[offset] = 1
            invalid = memoryview(payload) if offset is not None else memoryview(payload)[:-1]
            if run:
                with f.open('xb') as stream:
                    stream.write(invalid)
            c.pinned(f, hashlib.sha256(invalid).hexdigest())
            if offset is not None:
                payload[offset] = 7
            cmd[cmd.index('--load-ckpt')+1] = str(f)
        else:
            cmd += ['--f4', 'A']
        commands[key] = cmd
        if run:
            with (folder/(key+'.log')).open('xb') as log:
                status = subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT).returncode
            require(status == 1, f'{key}: expected a controlled native rejection, got {status}')
        log = (folder/(key+'.log')).read_text()
        require('error:' in log and re.search(reason, log, re.I) and '[Snapshot]' not in log and
                '[Draw]' not in log and not (folder/'final.loupf').exists(), f'Unexpected rejection: {key}')
    if run:
        c.save(folder/'commands.json', commands)
    require(read_json(folder/'commands.json') == commands and
            re.search(r'\[Selftest\] [1-9]\d* PASS, 0 FAIL -> ALL PASS', (folder/'selftest.log').read_text()),
            'Probe invocation or CLI selftest missing')
    replay(p, device, folder, run)
    return {f.name: c.sha(f) for f in folder.iterdir()}
