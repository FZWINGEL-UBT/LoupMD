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


def evidence(prepared, first, rest):
    p = s.prepared(prepared)
    require(p == dict(**inputs.plans(), build=p['build'], scripts=s.scripts()), 'Changed TRAIN fixture')
    cells = {}
    for group, digest, prior in (('first', first, None), ('rest', rest, first)):
        folder = s.ROOT/'runtime'/group
        c.pinned(folder/'exit.json', digest)
        seal = s.read(folder/'complete.json')
        fits, costs = s.review(p, prepared, group, prior)
        runtime = seal['loader']
        host = runtime['host']
        require(host in ('coraline', 'trillian', 'leto', 'leeloo', 'murphy'), 'Invalid receipt device')
        log = (folder/'guard.log').read_text()
        require(log.startswith(f'{host} GPU preflight PIDs: []\n') and
                re.findall(r'^START (\S+)$', log, re.M) == inputs.roster(group), 'Guard or launch order changed')
        if group == 'rest' and host != 'trillian':
            legacy = runtime['legacy']
            require(legacy['libraries'] == runtime['libraries'] and legacy['host'] == runtime['host'] and
                    legacy['sm'] == runtime['sm'] and legacy['binaries'] == dict(zip(
                        ('loup_f_train', 'loup_f_forces', 'loup_f_md'), s.loader.qa.BINARIES[runtime['sm']], strict=True)),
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
    require(parity['mode'] == ('historical' if host == 'trillian' else 'paired'), 'Not the matched V48 fixture')
    return dict(scope='TRAIN-only mechanical QA, no score or numerical clearance', decision='PASS',
                tag_base=p['tag_base'], invalidation=p['invalidation'], prepared=prepared, first=first, rest=rest,
                build={k: p['build'][k] for k in ('tree', 'sums', 'source', 'provenance')},
                reader=c.sha(Path(__file__)), data=p['data'], sample=p['mixed_source'],
                exposure={k: p[k] for k in ('single', 'fresh', 'resume')}, fits=cells,
                v48_force_delta_eV_per_A=parity, selftests_passed=int(summary),
                rejected=sorted(s.read(probes/'commands.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('publish', 'verify'))
    cli.add_argument('prepared')
    cli.add_argument('first')
    cli.add_argument('rest')
    args = cli.parse_args()
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '' and Path.cwd() == s.ROOT, 'Private CPU-only replay')
    measured = evidence(args.prepared, args.first, args.rest)
    path = s.ROOT/'results/mechanical.json'
    if args.stage == 'publish':
        c.save(path, measured)
    else:
        require(s.read(path) == measured, 'Changed public receipt')
        print('VERIFIED', c.sha(path))


if __name__ == '__main__':
    main()
