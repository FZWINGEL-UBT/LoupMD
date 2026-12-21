#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""V49 TRAIN-only mechanical QA, then a separately released fixed 24-cell screen.

Only launch (and its private guarded child) runs native programs. See F4_SCREEN.md.
"""
import argparse
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import ceiling as c
from ceiling import require
import f4_audit as audit
import f4_inputs as inputs
from f4_inputs import ROOT, ORDER, read_json as read
import f4_loader as loader


def scripts():
    return {path.name: c.sha(path) for path in map(Path, (__file__, audit.__file__, inputs.__file__,
                                                         loader.__file__, loader.qa.__file__, c.__file__))}


def collect(folder, skip=()):
    return {p.name: c.sha(p) for p in folder.iterdir() if p.name not in skip}


def prepare(tree, sums):
    build = inputs.sources(tree, sums)
    for sub in ('mixed', 'smoke', 'runs', 'runtime', 'results'):
        (ROOT/sub).mkdir()
    plan = inputs.plans(create=True)
    # The old order file also carries the unneeded smaller tiers; preserve the signed bytes.
    with (ROOT/'orders.json').open('xb') as f:
        f.write((c.ROOT/'orders.json').read_bytes())
    c.pinned(ROOT/'orders.json', inputs.ORDERS)
    c.save(ROOT/'prepared.json', dict(**plan, build=build, scripts=scripts()))
    prepared(c.sha(ROOT/'prepared.json'))


def prepared(sha):
    p = c.read(ROOT/'prepared.json', sha)
    c.pinned(c.GUARD, c.GUARD_SHA)
    c.pinned(ROOT/'orders.json', inputs.ORDERS)
    b = p['build']
    require(p['scripts'] == scripts() and b == inputs.sources(b['tree'], b['sums']), 'Changed code or package')
    return p


def stage_inputs(p, group):
    if group == 'rest':
        inputs.withdrawn()
        inputs.legacy()
        for name, digest in p['mixed'].items():
            c.pinned(ROOT/'mixed'/name, digest)
    seed = group if group in ORDER else '42'
    key = '16384-'+seed
    c.pinned(c.ROOT/'anchors'/key/'anchor.loupf', p['anchors'][key]['anchor.loupf'])
    manifest = c.read(c.DATA/'manifest.json', inputs.COHORT)
    for file in (('fit-16384.xyz', 'eval.xyz') if group in ORDER else ('fit-16384.xyz',)):
        c.pinned(c.DATA/file, manifest['files'][file]['sha256'])


def resource(folder, work):
    wall, rss = (folder/'usage.txt').read_text().split()
    require(0 < work['train_s'] <= float(wall) < math.inf and int(rss) > 0, 'Invalid native cost')
    return dict(train_s=work['train_s'], wall_s=float(wall), peak_kib=int(rss))


def record(p, sha, device, identity, study, ref, run=False):
    folder = ROOT/('runs' if study else 'smoke')/identity
    arm, seed = identity[2], identity[-2:]
    key = '16384-'+seed
    mixed = identity in (inputs.MIX, inputs.RESUME)
    resume = ROOT/'smoke'/inputs.MIX/'final.loupf' if identity == inputs.RESUME else None
    cmd = inputs.command(p, device['sm'], identity, study)
    if run:
        folder.mkdir()
        c.save(folder/'commands.json', cmd)
        print('START', identity, flush=True)
        c.execute(folder, ['/usr/bin/time', '-f', '%e %M', '-o', 'usage.txt', *cmd['train']], 'train.log')
    require(read(folder/'commands.json') == cmd, 'Different command')
    text = (folder/'train.log').read_text()
    header, movement = audit.states(folder, arm, None if mixed else p['species'], p['headers'][seed]['e0'],
                                    mixed=mixed, resume=resume, epoch=32 if study else 1)
    if study:
        require(device == {k: ref[k] for k in ('host', 'gpu', 'sm')}, 'Not the reference device')
        curve = audit.full_work(text, arm, int(seed), ref['curve'], read(ROOT/'orders.json')[key])
        for tag in ('E32-fit', 'E32-eval'):
            if run:
                c.execute(folder, cmd[tag], tag+'.csv')
            with (folder/(tag+'.csv')).open() as f:
                require(f.readline().strip() == '# zbl=4' and f.readline().strip() ==
                        'frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz', 'Changed native producer')
    else:
        plan = p['resume' if resume else 'fresh' if mixed else 'single']
        curve = [audit.smoke_work(text, arm, plan)]
    anchor = None if mixed else p['anchors'][key]['anchor.loupf']
    result = dict(name=identity, arch='F4'+arm, seed=int(seed), recipe='C', n=audit.N if not mixed else 512,
                  scope='fixed E32' if study else 'mechanical TRAIN only', prepared=sha, anchor=anchor,
                  files=collect(folder, ('fit.json',)), curve=curve, header=header, movement=movement, **device)
    cost = resource(folder, curve[-1])
    if run:
        c.save(folder/'fit.json', result)
        print('COMPLETE', identity, cost, flush=True)
    require(result == read(folder/'fit.json'), f'{identity}: mismatch')
    return c.sha(folder/'fit.json'), cost


def gate_file(sha, digest):
    """Independent conclusions are owner-signed inputs, not inferred from a trainer exit."""
    gates = c.read(ROOT/'gates.json', digest)
    invalid = c.read(inputs.INVALID/'INVALID.json', inputs.INVALIDATION)
    require(not {sha, gates['first'], gates['rest']}.intersection(
        invalid[k] for k in ('prepared', 'first', 'rest')), 'Withdrawn V49 training evidence')
    require(gates['prepared'] == sha and gates['first'] == c.sha(ROOT/'runtime/first/exit.json') and
            gates['rest'] == c.sha(ROOT/'runtime/rest/exit.json') and gates['decision'] == 'PASS', 'Uncleared QA')
    require({'numerics', 'graph_eager', 'sanitizer', 'technical'} <= set(gates['evidence']), 'Incomplete QA')
    for row in gates['evidence'].values():
        path = Path(row['path']).resolve(strict=True)
        require(row['decision'] == 'PASS' and path.is_relative_to(c.HOME), 'QA hold')
        require(not path.is_relative_to(inputs.INVALID) and row['sha256'] not in
                (invalid['independent_fp64_receipt'], invalid['superseded_mechanical_sha256']),
                'Withdrawn V49 evidence cannot clear a new build')
        c.pinned(path, row['sha256'])
    return gates


def guard_group(p, sha, group, prior):
    if group == 'first':
        require(prior is None, 'No prerequisite for initial TRAIN-only smoke')
        return None
    if group == 'rest':
        require(prior and prior == c.sha(ROOT/'runtime/first/exit.json'), 'Unconfirmed G42 smoke')
        review(p, sha, 'first', None)
        return None
    consent = c.read(ROOT/'approval.json', prior)
    require(consent['prepared'] == sha, 'Wrong approved build')
    gate_file(sha, consent['gates'])
    return consent['references'][group]


def idle():
    def query(q):
        return subprocess.check_output(['nvidia-smi', '--query-'+q, '--format=csv,noheader,nounits'], text=True).strip()
    gpu = query('gpu=name,uuid,driver_version,compute_cap')
    free, used, util = map(int, query('gpu=memory.free,memory.used,utilization.gpu').split(','))
    host_bytes = int(re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M)[1])*1024
    busy = bool(query('compute-apps=pid'))
    obs = dict(gpu=gpu, free_mib=free, used_mib=used, util=util, host_bytes=host_bytes, busy=busy, ns=time.time_ns())
    print('ADMISSION', obs, flush=True)
    if busy or util or used >= 512 or free < 14336 or host_bytes < 16*1024**3:
        raise SystemExit(75)
    return obs


def runtime(build, sm, group, host):
    check = loader.verify(build['sums'], sm, build['package'])
    if group == 'rest' and host != 'trillian':
        check['legacy'] = loader.qa.verify(sm, inputs.legacy_src(sm))
    return check


def dispatch(p, sha, group, prior, host, child):
    require(platform.node().split('.')[0] == host, 'Different release host')
    ref = guard_group(p, sha, group, prior)
    if ref:
        require(ref['host'] == host, 'Not the assigned seed host')
    folder = ROOT/'runtime'/group
    build = p['build']
    sm = '86' if host in ('trillian', 'coraline') else '89'
    if child:
        require(str(c.GUARD).encode() in Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0'),
                'Owner guard required')
        admission = read(folder/'admission.json')
        device = admission['device']
        require(admission['prepared'] == sha and admission['prior'] == prior and
                (device['host'], device['sm']) == (host, sm), 'Guard plan mismatch')
        require(0 <= time.time_ns()-admission['samples'][-1]['ns'] < 120*10**9, 'Stale guard window')
        actual = runtime(build, sm, group, host)
        require(admission['loader'] == actual, 'Loader changed inside guard')
        stage_inputs(p, group)
        c.admit(argparse.Namespace(**device), p)
        completed = {}
        for identity in inputs.roster(group):
            time.sleep(1)
            require(idle()['gpu'] == device['gpu'], 'Accelerator changed')
            completed[identity], _ = record(p, sha, device, identity, group in ORDER, ref, run=True)
        probes = inputs.probes(p, device, run=True) if group == 'rest' else {}
        c.save(folder/'complete.json', dict(loader=actual, fits=completed, probes=probes))
        return
    folder.mkdir()
    stage_inputs(p, group)
    check = runtime(build, sm, group, host)
    samples = [idle()]
    for _ in range(2):
        time.sleep(10)
        samples.append(idle())
    gpu = samples[0]['gpu']
    require(all(s['gpu'] == gpu for s in samples) and gpu.endswith(sm[0]+'.'+sm[1]) and
            (not ref or gpu == ref['gpu']), 'Changed device, driver or compute capability')
    device = dict(host=host, sm=sm, gpu=gpu)
    argv = ['python3', '-B', str(c.GUARD), sys.executable, '-B', str(Path(__file__).resolve()),
            'guarded', sha, group, host] + ([prior] if prior else [])
    c.save(folder/'admission.json', dict(group=group, prepared=sha, prior=prior, loader=check, samples=samples,
                                          device=device, argv=argv))
    with (folder/'guard.log').open('xb') as log:
        status = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
    if status:
        print('HOLD', group, status, folder, flush=True)
        raise SystemExit(status if status > 0 else 128-status)
    require((folder/'complete.json').is_file(), 'No final evidence')
    c.save(folder/'exit.json', dict(status=status, files=collect(folder)))


def review(p, sha, group, prior, ref=None):
    folder = ROOT/'runtime'/group
    require(read(folder/'exit.json') == dict(status=0, files=collect(folder, ('exit.json',))), 'Guard evidence mismatch')
    start, finish = (read(folder/file) for file in ('admission.json', 'complete.json'))
    device = start['device']
    samples, check = start['samples'], start['loader']
    require(start['prepared'] == sha and start['group'] == group and start['prior'] == prior and
            check == finish['loader'] and check['host'] == device['host'] and check['sm'] == device['sm'] and
            check['libraries'] == loader.qa.LIBRARIES and check['sums'] == p['build']['sums'] and
            check['binaries'] == p['build']['binaries'][device['sm']], 'Runtime mismatch')
    require(len(samples) == 3 and all(not s['busy'] and s['util'] == 0 and s['gpu'] == device['gpu'] and
            s['used_mib'] < 512 and s['free_mib'] >= 14336 and s['host_bytes'] >= 16*1024**3 for s in samples) and
            all(b['ns']-a['ns'] >= 10**10 for a, b in zip(samples, samples[1:])), 'Invalid idle evidence')
    fits, costs = {}, {}
    for identity in inputs.roster(group):
        fits[identity], costs[identity] = record(p, sha, device, identity, group in ORDER, ref)
    require(fits == finish['fits'] and finish['probes'] == (inputs.probes(p, device) if group == 'rest' else {}),
            'Group evidence mismatch')
    return fits, costs


def approval(p, sha, gates):
    ga = gate_file(sha, gates)
    require(p == dict(**inputs.plans(), build=p['build'], scripts=scripts()), 'Changed admission data')
    review(p, sha, 'first', None)
    review(p, sha, 'rest', ga['first'])
    return dict(prepared=sha, gates=gates, references=inputs.controls(p))


def result(p, sha, token, publish=False):
    frozen = c.read(ROOT/'approval.json', token)
    require(approval(p, sha, frozen['gates']) == frozen, 'Unmatched historical controls')
    fits, costs, exits = {}, {}, {}
    for seed, ref in frozen['references'].items():
        ids, usage = review(p, sha, seed, token, ref)
        fits.update(ids)
        costs.update(usage)
        exits[seed] = c.sha(ROOT/'runtime'/seed/'exit.json')
    require(len(fits) == 24 and set(fits) == {f.name for f in (ROOT/'runs').iterdir()}, 'Incomplete F4 roster')
    runtime = dict(groups=exits, prepared=sha, approval=token, fits=fits)
    out = ROOT/'results'
    if publish:
        c.save(out/'runtime.json', runtime)
    require(read(out/'runtime.json') == runtime, 'Signed groups changed')
    native = {identity: c.read(ROOT/'runs'/identity/'fit.json', digest)['curve'][-1]
              for identity, digest in fits.items()}
    ledger = dict(data=p['data'], prepared=sha, build=p['build'], approval=token, anchors=p['anchors'], fits=fits,
                  resources=costs, native_terminal=native, runtime=c.sha(out/'runtime.json'),
                  facto=inputs.F_REPORT, facto_runtime=inputs.F_RUNTIME)
    if publish:
        c.save(out/'f4.json', ledger)
    return ledger


def verify(training_sha):
    """Read-only CPU replay used by the independent scorer. No partial roster is admissible."""
    signed = c.read(ROOT/'results/f4.json', training_sha)
    sha = signed['prepared']
    require(signed == result(prepared(sha), sha, signed['approval']), 'Unverified F4 report')
    return signed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stage = cli.add_subparsers(dest='stage', required=True)
    prep = stage.add_parser('prepare')
    prep.add_argument('tree')
    prep.add_argument('sums')
    for key in ('launch', 'guarded'):
        run = stage.add_parser(key)
        run.add_argument('prepared')
        run.add_argument('group', choices=('first', 'rest', *ORDER))
        run.add_argument('host', choices=('leto', 'leeloo', 'trillian', 'coraline', 'murphy'))
        run.add_argument('prior', nargs='?')
    for key in ('seal', 'report'):
        action = stage.add_parser(key)
        action.add_argument('prepared')
        action.add_argument('digest')
    stage.add_parser('verify').add_argument('training')
    args = cli.parse_args()
    require(Path.cwd() == ROOT and all(os.getenv(k) == str(ROOT) for k in ('HOME', 'TMPDIR')),
            'Work only in the private study root')
    if args.stage in ('launch', 'guarded'):
        dispatch(prepared(args.prepared), args.prepared, args.group, args.prior, args.host, args.stage == 'guarded')
        return
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '', 'CPU-only stage')
    if args.stage == 'prepare':
        prepare(args.tree, args.sums)
    elif args.stage == 'verify':
        print('VERIFIED', len(verify(args.training)['fits']), args.training)
    elif args.stage == 'seal':
        c.save(ROOT/'approval.json', approval(prepared(args.prepared), args.prepared, args.digest))
    else:
        result(prepared(args.prepared), args.prepared, args.digest, publish=True)


if __name__ == '__main__':
    main()
