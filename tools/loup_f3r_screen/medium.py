#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-M capacity probe on signed S29 C/P cells (arXiv:2612.16718)."""
import argparse
import os
from pathlib import Path

import ceiling as c
from ceiling import require, pinned, read, save, sha

ROOT = c.HOME/'loup-f3r-medium-run-v1'
PKG = c.HOME/'loup-f3r-kernel/mirap47'
CONTROL = '28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760'
TIERS = (16384,2048)
WORK = ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')


def cells(n,seed):
    for code in ('CP' if seed%2==0 else 'PC'):
        yield f'M-{code}-{n}-{seed}','M',code


def reference():
    release = read(c.ROOT/'results/ceiling.json',CONTROL)
    before = read(c.ROOT/'prepared.json',release['prepared'])
    pinned(c.ROOT/'tools/loup_f3r_screen/ceiling.py',before['runner'])
    return release,before


def controls():
    # Read-only reconstruction with the shared reader, never republish to the old root.
    release,before = reference()
    build = before['build']
    require(build==c.package(build['pin'],build['sums'],build['qa']),'Different B/S package')
    orders = read(c.ROOT/'orders.json',before['orders'])
    m = c.dataset(before['data'])
    require(len(release['fits'])==72 and c.review(release['prepared'],before,m,orders)==release,
            'Historical B/S release did not reproduce')
    for n in TIERS:
        for seed in c.SEEDS:
            require(c.draws(n,seed)==orders[f'{n}-{seed}'],'Wrong original permutation')
    save(ROOT/'controls.json',dict(controls=CONTROL,orders=before['orders'],runner=sha(Path(__file__)),
                                  shared=sha(Path(c.__file__))))


def prepare(args):
    release,before = reference()
    signed = read(ROOT/'controls.json',args.replay)
    require(signed==dict(controls=CONTROL,orders=before['orders'],runner=sha(Path(__file__)),
                        shared=sha(Path(c.__file__))), 'Different replay')
    build = c.package(args.pin,args.sums,args.qa,pkg=PKG)
    names = [name for n in TIERS for s in c.SEEDS for name,_,_ in cells(n,s)]
    require(len(set(names))==12 and not set(names).intersection(release['fits']),'Wrong scope')
    (ROOT/'runs').mkdir()
    (ROOT/'orders.json').symlink_to(pinned(c.ROOT/'orders.json',before['orders']))
    save(ROOT/'prepared.json',dict(**signed,replay=args.replay,build=build,names=names,
         data=before['data'],species=before['species']))


def device(gpu):
    name,uuid,driver,cap = gpu.split(', ')
    require(uuid.startswith('GPU-'),'Missing GPU identity')
    return name,driver,cap


def compare(release,fit):
    key = 'S'+fit['name'][1:]
    small = read(c.ROOT/'runs'/key/'fit.json',release['fits'][key])
    require(device(fit['gpu'])==device(small['gpu']) and fit['sm']==small['sm'] and
            fit['anchor']==small['anchor'] and fit['header']['e0']==small['header']['e0'],
            'Changed paired hardware class, reference or anchor')
    require(all(a[k]==b[k] for a,b in zip(fit['curve'],small['curve'],strict=True) for k in WORK),
            'Changed cumulative work or graph')
    return fit['gpu']==small['gpu']


def run(args,p,m,orders,release):
    n,seed = args.n,args.seed
    key = f'{n}-{seed}'
    directory = c.ROOT/'anchors'/key
    for name,digest in release['anchors'][key].items():
        pinned(directory/name,digest)
    for stem in ('eval',f'fit-{n}'):
        pinned(c.DATA/(stem+'.xyz'),m['files'][stem+'.xyz']['sha256'])
    for name,_,_ in cells(n,seed):
        require(name in p['names'] and not (ROOT/'runs'/name).exists(),'Existing or unapproved cell')
    original = 'S-C-'+key
    base = read(c.ROOT/'runs'/original/'fit.json',release['fits'][original])
    require(device(args.gpu)==device(base['gpu']),'Different accelerator class')
    anchor,model = c.load_anchor(directory,n,seed,base['sm'],p)
    identity = c.admit(args,p)
    c.run_group(ROOT,PKG,cells(n,seed),args,p,m,orders[key],identity,anchor,model,
                release['anchors'][key]['anchor.loupf'])


def report(args,p,orders,release):
    result = c.review(args.prepared,p,c.dataset(p['data']),orders,root=ROOT,pkg=PKG,
                      tiers=TIERS,group=cells,architectures='M')
    require(len(result['fits'])==12 and all(a==release['anchors'][k] for k,a in result['anchors'].items()),
            'Incomplete pairs or changed anchor metadata')
    same = {k:compare(release,read(ROOT/'runs'/k/'fit.json',v)) for k,v in result['fits'].items()}
    (ROOT/'results').mkdir()
    save(ROOT/'results/medium.json',dict(**result,controls=CONTROL,same_device=same))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('controls')
    pre = sub.add_parser('prepare')
    for key in ('replay','pin','sums','qa'):
        pre.add_argument(key)
    launch = sub.add_parser('run')
    launch.add_argument('prepared')
    launch.add_argument('n',type=int,choices=TIERS)
    launch.add_argument('seed',type=int,choices=c.SEEDS)
    launch.add_argument('host')
    launch.add_argument('gpu')
    sub.add_parser('report').add_argument('prepared')
    args = cli.parse_args()
    require(Path.cwd()==ROOT and os.environ['TMPDIR']==os.environ['HOME']==str(ROOT),'Private workspace')
    require(args.stage=='run' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pinned(c.GUARD,c.GUARD_SHA)
    if args.stage=='controls':
        controls()
        return
    if args.stage=='prepare':
        prepare(args)
        return
    p = read(ROOT/'prepared.json',args.prepared)
    pinned(Path(__file__),p['runner'])
    pinned(Path(c.__file__),p['shared'])
    pinned(ROOT/'controls.json',p['replay'])
    release,before = reference()
    require(p['controls']==CONTROL and p['orders']==before['orders'] and p['data']==before['data'] and
            p['species']==before['species'],'Different historical inputs')
    orders = read(ROOT/'orders.json',p['orders'])
    build = p['build']
    require(build==c.package(build['pin'],build['sums'],build['qa'],pkg=PKG),'Changed M package')
    if args.stage=='run':
        run(args,p,read(c.DATA/'manifest.json',p['data']),orders,release)
    else:
        report(args,p,orders,release)


if __name__=='__main__':
    main()
