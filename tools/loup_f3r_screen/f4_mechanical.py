#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Reconstruct the public TRAIN-only V49 mechanical receipt. No model execution."""
import argparse
import os
from pathlib import Path
import re

import ceiling as c
from ceiling import require
import f4_inputs as inputs
import f4_screen as s

PREPARED = 'fbd3e2ac66f4c1ae09f1884231837acf3cac69b669ff4fd7c2439a61d6d1710b'
FIRST = '60169442bfc4e93ef31967bb4bc681de1d21317d41b78a003263399bcffcafa2'
REST = '43ea97b940a8ebd96e2c2b4c14818294ae3c6e1a312b07e9be4ffb325f9313e2'


def holds():
    """Preserve the two pre-guard failures; neither began a training attempt."""
    old = '38e973d5afd7eb678137d9d8d8abc9bbe947486feb0665dbc7e4e7f567dddcf9'
    held = c.HOME/('loup-f4-screen-hold-'+old[:12])
    log = '1bacc7549d16da943ab50ca2ff1d07a814f772ad01085da2e3a6d24edcf7c553'
    c.pinned(held/'prepared.json', old)
    c.pinned(held/'first-launch.log', log)
    require(not (held/'runtime/first').exists() and not any((held/'smoke').iterdir()), 'Unexpected old training data')
    denied = c.HOME/('loup-f4-screen-hold-trillian-'+PREPARED[:12])
    sums = '6c6238bc67d856f712b538e6e95e467fe34580b05fcc652c867bf267ee89136b'
    for line in c.pinned(denied/'sha256sums', sums).read_text().splitlines():
        digest, name = line.split('  ')
        c.pinned(denied/name, digest)
    require(not any((denied/'runtime/first').iterdir()), 'Unexpected denied-slot runtime files')
    return dict(preflight=dict(prepared=old, reason='script binding', updates=0, log=log),
                trillian=dict(reason='busy', exit=75, updates=0, manifest=sums))


def evidence():
    p = s.prepared(PREPARED)
    require(p == dict(**inputs.plans(), build=p['build'], scripts=s.scripts()), 'Changed TRAIN fixture')
    cells = {}
    for group, digest, prior in (('first', FIRST, None), ('rest', REST, FIRST)):
        folder = s.ROOT/'runtime'/group
        c.pinned(folder/'exit.json', digest)
        seal = s.read(folder/'complete.json')
        fits, costs = s.review(p, PREPARED, group, prior)
        runtime = seal['loader']
        require(runtime['host'] == 'coraline' and runtime['sm'] == '86', 'Wrong receipt device')
        log = (folder/'guard.log').read_text()
        require(log.startswith('coraline GPU preflight PIDs: []\n') and
                re.findall(r'^START (\S+)$', log, re.M) == inputs.roster(group), 'Guard or launch order changed')
        if group == 'rest':
            legacy = runtime['legacy']
            require(legacy['libraries'] == runtime['libraries'] and legacy['host'] == runtime['host'] and
                    legacy['sm'] == runtime['sm'] and legacy['binaries'] == dict(zip(
                        ('loup_f_train', 'loup_f_forces', 'loup_f_md'), s.loader.qa.BINARIES['86'], strict=True)),
                    'Legacy release not authenticated on the same host')
        for name, fit_sha in fits.items():
            fit = c.read(s.ROOT/'smoke'/name/'fit.json', fit_sha)
            row, = fit['curve']
            if name not in (inputs.MIX, inputs.RESUME):
                require(row['s1_edges'] == 2390110, 'Different 6 A list')
            cells[name] = dict(fit=fit_sha, active_live_ema=len(fit['movement']), parameters=fit['header']['width'],
                               s1_edges=row['s1_edges'], **costs[name])
    probes = s.ROOT/'smoke/probes'
    summary, = re.findall(r'\[Selftest\] (\d+) PASS, 0 FAIL -> ALL PASS', (probes/'selftest.log').read_text())
    parity = s.read(probes/'parity.json')
    require(parity['mode'] == 'paired', 'Not the matched V48 fixture')
    return dict(scope='TRAIN-only mechanical QA, no score or numerical clearance', decision='PASS',
                station='coraline', prepared=PREPARED, first=FIRST, rest=REST,
                build={k: p['build'][k] for k in ('tree', 'sums', 'source', 'provenance')},
                reader=c.sha(Path(__file__)), data=p['data'], sample=p['mixed_source'],
                exposure={k: p[k] for k in ('single', 'fresh', 'resume')}, fits=cells,
                v48_force_delta_eV_per_A=parity, selftests_passed=int(summary),
                rejected=sorted(s.read(probes/'commands.json')), holds=holds())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('publish', 'verify'))
    args = cli.parse_args()
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '' and Path.cwd() == s.ROOT, 'Private CPU-only replay')
    measured = evidence()
    path = s.ROOT/'results/mechanical.json'
    if args.stage == 'publish':
        c.save(path, measured)
    else:
        require(s.read(path) == measured, 'Changed public receipt')
        print('VERIFIED', c.sha(path))


if __name__ == '__main__':
    main()
