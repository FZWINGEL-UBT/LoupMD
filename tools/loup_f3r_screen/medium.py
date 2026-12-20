#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Nested C/P extensions: MIRAP-M and FACTO-S reconstruction (arXiv:2612.16718, 2611.03276v2)."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

import ceiling as c
from ceiling import require, pinned, read, save, sha

CONTROL = '28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760'
M_RELEASE = 'eaafa5618866956eda23caa0d23969793a87f080ab606fb74a9167a8ba928114'
TIERS = (16384,2048)
WORK = ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')


@dataclass(frozen=True)
class Trial:
    name: str
    arch: str
    pkg: Path

    @property
    def root(self):
        return c.HOME/f'loup-f3r-{self.name}-run-v1'

    def cells(self,n,seed):
        for code in ('CP' if seed%2==0 else 'PC'):
            yield f'{self.arch}-{code}-{n}-{seed}',self.arch,code


MEDIUM = Trial('medium','M',c.HOME/'loup-f3r-kernel/mirap47')
FACTO = Trial('facto','F',c.HOME/'loup-f3r-kernel/facto48')


def reference():
    release = read(c.ROOT/'results/ceiling.json',CONTROL)
    before = read(c.ROOT/'prepared.json',release['prepared'])
    pinned(c.ROOT/'tools/loup_f3r_screen/ceiling.py',before['runner'])
    return release,before


def binding(trial,before):
    result = dict(controls=CONTROL,orders=before['orders'],runner=sha(Path(__file__)),shared=sha(Path(c.__file__)))
    if trial==FACTO:
        result['medium'] = M_RELEASE
    return result


def controls(trial):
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
    if trial==FACTO:
        medium = read(MEDIUM.root/'results/medium.json',M_RELEASE)
        p = read(MEDIUM.root/'prepared.json',medium['prepared'])
        for key,file in [('runner','medium.py'),('shared','ceiling.py')]:
            pinned(MEDIUM.root/'tools/loup_f3r_screen'/file,p[key])
        build = p['build']
        require(build==c.package(build['pin'],build['sums'],build['qa'],pkg=MEDIUM.pkg) and
                p['orders']==before['orders'] and p['data']==before['data'] and
                summarize(MEDIUM,medium['prepared'],p,orders,release,m)==medium,'Changed M controls')
    save(trial.root/'controls.json',binding(trial,before))


def prepare(trial,args):
    release,before = reference()
    signed = read(trial.root/'controls.json',args.replay)
    require(signed==binding(trial,before),'Different replay')
    build = c.package(args.pin,args.sums,args.qa,pkg=trial.pkg)
    names = [name for n in TIERS for s in c.SEEDS for name,_,_ in trial.cells(n,s)]
    require(len(set(names))==12 and not set(names).intersection(release['fits']),'Wrong scope')
    (trial.root/'runs').mkdir()
    (trial.root/'orders.json').symlink_to(pinned(c.ROOT/'orders.json',before['orders']))
    save(trial.root/'prepared.json',dict(**signed,replay=args.replay,build=build,names=names,
         data=before['data'],species=before['species']))


def device(gpu):
    name,uuid,driver,cap = gpu.split(', ')
    require(uuid.startswith('GPU-'),'Missing GPU identity')
    return name,driver,cap


def compare(release,fit,root=c.ROOT,arch='S'):
    key = arch+fit['name'][1:]
    small = read(root/'runs'/key/'fit.json',release['fits'][key])
    require(device(fit['gpu'])==device(small['gpu']) and fit['sm']==small['sm'] and
            fit['anchor']==small['anchor'] and fit['header']['e0']==small['header']['e0'],
            'Changed paired hardware class, reference or anchor')
    require(all(a[k]==b[k] for a,b in zip(fit['curve'],small['curve'],strict=True) for k in WORK),
            'Changed cumulative work or graph')
    return fit['gpu']==small['gpu']


def run(trial,args,p,m,orders,release):
    n,seed = args.n,args.seed
    key = f'{n}-{seed}'
    directory = c.ROOT/'anchors'/key
    for name,digest in release['anchors'][key].items():
        pinned(directory/name,digest)
    for stem in ('eval',f'fit-{n}'):
        pinned(c.DATA/(stem+'.xyz'),m['files'][stem+'.xyz']['sha256'])
    for name,_,_ in trial.cells(n,seed):
        require(name in p['names'] and not (trial.root/'runs'/name).exists(),'Existing or unapproved cell')
    original = 'S-C-'+key
    base = read(c.ROOT/'runs'/original/'fit.json',release['fits'][original])
    require(device(args.gpu)==device(base['gpu']),'Different accelerator class')
    anchor,model = c.load_anchor(directory,n,seed,base['sm'],p)
    identity = c.admit(args,p)
    c.run_group(trial.root,trial.pkg,trial.cells(n,seed),args,p,m,orders[key],identity,anchor,model,
                release['anchors'][key]['anchor.loupf'])


def summarize(trial,prepared,p,orders,release,m):
    result = c.review(prepared,p,m,orders,root=trial.root,pkg=trial.pkg,
                      tiers=TIERS,group=trial.cells,architectures=trial.arch)
    require(len(result['fits'])==12 and all(a==release['anchors'][k] for k,a in result['anchors'].items()),
            'Incomplete pairs or changed anchor metadata')
    fits = {k:read(trial.root/'runs'/k/'fit.json',v) for k,v in result['fits'].items()}
    result.update(controls=CONTROL,same_device={k:compare(release,f) for k,f in fits.items()})
    if trial==FACTO:
        medium = read(MEDIUM.root/'results/medium.json',M_RELEASE)
        result.update(medium=M_RELEASE,same_medium={k:compare(medium,f,MEDIUM.root,'M') for k,f in fits.items()})
        result['resources'] = {}
        for k,f in fits.items():
            wall,rss = (trial.root/'runs'/k/'usage.txt').read_text().split()
            result['resources'][k] = dict(train_s=f['curve'][-1]['train_s'],wall_s=float(wall),peak_kib=int(rss))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--facto',action='store_true',help='Use the separate FACTO-S reconstruction release')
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
    trial = FACTO if args.facto else MEDIUM
    root = trial.root
    require(Path.cwd()==root and os.environ['TMPDIR']==os.environ['HOME']==str(root),'Private workspace')
    require(args.stage=='run' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pinned(c.GUARD,c.GUARD_SHA)
    if args.stage=='controls':
        controls(trial)
        return
    if args.stage=='prepare':
        prepare(trial,args)
        return
    p = read(root/'prepared.json',args.prepared)
    release,before = reference()
    replay = read(root/'controls.json',p['replay'])
    require(replay==binding(trial,before) and all(p[k]==v for k,v in replay.items()) and
            p['data']==before['data'] and p['species']==before['species'],'Different historical inputs')
    orders = read(root/'orders.json',p['orders'])
    build = p['build']
    require(build==c.package(build['pin'],build['sums'],build['qa'],pkg=trial.pkg),'Changed package')
    if args.stage=='run':
        run(trial,args,p,read(c.DATA/'manifest.json',p['data']),orders,release)
    else:
        result = summarize(trial,args.prepared,p,orders,release,c.dataset(p['data']))
        (root/'results').mkdir()
        save(root/'results'/f'{trial.name}.json',result)


if __name__=='__main__':
    main()
