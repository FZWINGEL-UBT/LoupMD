#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fresh reservation for never-started cells only; no refits or checkpoint resumes."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import ceiling as c
from ceiling import ROOT, require, pinned, read, sha, save

PREPARED = '5ee8bbcb26c2f85653f01bb622a2ef0a5ee94a5abfc9c88f847e8b6a4e385ef8'
GPU = 'NVIDIA RTX A4000, GPU-8f056f89-02be-37bf-5878-3fcf27e6828e, 595.99.02, 8.6'
PREFIX = (
    '41778e9790b1dc589ecda1999afac1a02437837fd9496ffa785e2ec5ffc6b658',
    '2113a16fb1112e3164fcb8a66d46565034fb2134a972fd3a2fb1716d362aa8e7',
    'b1d8d8155a1dbeb5c274a7ed450697e2f47459d662047a01cf6163af49f8247a',
    '8d666b6f99ada99f3a0391c2d7d5e7a907ac25d2d9b5a7366d3843e357a87806',
    '08bc72481d082ed4830d3d61781e303c248d3d0859a8e3d3b95a14f5471f6744',
    'd586ec2a5fa150c0ca49066c0bfd73452be44840a5e557e3a45ccc361944e869',
    'c662e005d5de137533539efae501adea7e1bbd69f31bfb63a66d1e26b703a32c',
)
N,SEED,SM = 16384,42,'86'
KEY = f'{N}-{SEED}'


def admit():
    p = read(ROOT/'prepared.json',PREPARED)
    pinned(Path(c.__file__),p['runner'])
    pinned(c.GUARD,c.GUARD_SHA)
    build = p['build']
    require(c.package(build['pin'],build['sums'],build['qa'])==build,'Changed native package')
    m = read(c.DATA/'manifest.json',p['data'])
    for key in ('fit-16384.xyz','eval.xyz'):
        pinned(c.DATA/key,m['files'][key]['sha256'])
    order = read(ROOT/'orders.json',p['orders'])[KEY]
    directory = ROOT/'anchors'/KEY
    anchor,model = c.load_anchor(directory,N,SEED,SM,p)
    digest = sha(directory/'anchor.loupf')
    complete,starts,pending = {},{},[]
    for i,(name,arch,code) in enumerate(c.cells(N,SEED)):
        folder = ROOT/'runs'/name
        if i>=len(PREFIX):
            require(not folder.exists(),'Refusing to restart '+name)
            pending.append((name,arch,code))
            continue
        fit = read(folder/'fit.json',PREFIX[i])
        require(fit['prepared']==PREPARED and fit['gpu']==GPU and fit['host']=='coraline' and fit['anchor']==digest,
                'Wrong anchor or device')
        for file,h in fit['files'].items():
            pinned(folder/file,h)
        require(json.loads((folder/'commands.json').read_text())==c.commands(N,SEED,SM,arch,code) and
                c.audit(folder,anchor,model,N,SEED,arch,code,p,m,order)==(fit['header'],fit['curve']),
                'Changed historical command, checkpoint or log')
        start = fit['files']['epoch-0.loupf']
        require(starts.setdefault(arch,start)==start,'Different architecture start')
        complete[name] = PREFIX[i]
    release = dict(prepared=PREPARED,runner=sha(Path(__file__)),gpu=GPU,anchor=digest,starts=starts,completed=complete,
                   pending=[name for name,_,_ in pending],stop='Strict inter-cell PID check exited 75 before B-R')
    return release,pending,anchor,model,p,m,order


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','run'])
    cli.add_argument('--release')
    args = cli.parse_args()
    require(Path.cwd()==ROOT and os.environ['TMPDIR']==os.environ['HOME']==str(ROOT),'Private workspace')
    release,pending,anchor,model,p,m,order = admit()
    paper = ROOT/'continuation.json'
    if args.stage=='prepare':
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
        save(paper,release)
        return
    require(read(paper,args.release)==release and platform.node().split('.')[0]=='coraline' and
            str(c.GUARD).encode() in Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0'),
            'Wrong continuation or missing guard')
    for i in range(3):
        if i:
            time.sleep(1)
        require(c.idle()==GPU,'Changed accelerator')
    for name,arch,code in pending:
        time.sleep(1)
        require(c.idle()==GPU,'Device changed')
        folder = ROOT/'runs'/name
        folder.mkdir()
        commands = c.commands(N,SEED,SM,arch,code)
        save(folder/'commands.json',commands)
        print('LAUNCH',name,flush=True)
        c.execute(folder,commands['train'],'train.log')
        header,curve = c.audit(folder,anchor,model,N,SEED,arch,code,p,m,order)
        pinned(folder/'epoch-0.loupf',release['starts'][arch])
        for tag,argv in commands.items():
            if tag!='train':
                c.execute(folder,argv,tag+'.csv')
        files = {f.name:sha(f) for f in folder.iterdir()}
        require(files['epoch-32.loupf']==files['final.loupf'],'Not terminal EMA')
        save(folder/'fit.json',dict(name=name,arch=arch,recipe=code,n=N,seed=SEED,prepared=PREPARED,
             host='coraline',gpu=GPU,sm=SM,files=files,curve=curve,anchor=release['anchor'],header=header,
             continuation=args.release))
        print('FINISHED',name,curve[-1],flush=True)


if __name__=='__main__':
    main()
