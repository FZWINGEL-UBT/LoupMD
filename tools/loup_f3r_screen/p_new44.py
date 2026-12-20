#!/usr/bin/env python3
"""Preserve the yielded MT44; authorize only an independent MT44 at step zero."""
from pathlib import Path
import platform
import subprocess
import sys
import time

import p_transfer as p
from p_transfer import require, save, sha256, sp


PREPARED = 'a7ac505ecac5bb6d5ce057b60b8d100618891ec21821a97ead74e6f99f04fd3c'
INTERRUPTION = '2b9b4c55af85468c237af3297846a4eeb4fded7459abae2b81b93a3b69c9e4d5'
BT44 = 'ef4160d59513eabebc694d7c94bf0f9f2911651f3c8b2a6961124617d477b88d'
NAME = 'MT-44'
HOST = 'leeloo'


def admission(root, new):
    frozen, info, manifest = p.approved(root, PREPARED)
    spec = p.plan(root, frozen, info, HOST, 'MT')
    cmd = frozen['commands'][NAME]
    archive = root/'attempts/leeloo-172928'
    failed = root/'pending'/NAME
    require(sha256(archive/'SHA256SUMS')==INTERRUPTION and (root/'leeloo.exit').read_text().strip()=='75',
            'Wrong guard interruption')
    records = {}
    for line in (archive/'SHA256SUMS').read_text().splitlines():
        h,name = line.split()
        original = (root/'pending' if name.startswith(NAME+'/') else root)/name
        require(sha256(original)==sha256(archive/name)==h,'Changed partial record')
        records[name] = h
    text = (failed/'train.log').read_text()
    work, snapshots, draw = [list(p.fields(text,k)) for k in ('Work','Snapshot','Draw')]
    require(len(work)==8 and len(snapshots)==9 and len(draw)==9 and snapshots[-1]['updates']=='32768' and
            not (failed/'final.loupf').exists() and sp.load(failed/'plan.json')==spec and
            sp.load(failed/'command.json')==cmd and sha256(failed/'epoch-0.loupf')==spec['start'] and
            sha256(Path(spec['origin']))==spec['start'] and cmd[cmd.index('--load-ckpt')+1]==spec['origin'],
            'Not the original interrupted command')
    bt = root/'runs/BT-44'
    receipt = sp.load(bt/'fit.json')
    require(receipt['final']==BT44 and sha256(bt/'final.loupf')==BT44 and
            all(sha256(bt/k)==v for k,v in receipt['files'].items()),'Changed completed BT44')
    conf = dict(scope='Unscored interrupted MT44 E9. New independent step-zero MT44 only; no optimizer continuation.',
                archive=INTERRUPTION, files=records, last_completed=work[-1], next_draw=draw[-1],
                root=str(root), sibling=str(new), bt=BT44, bt_receipt=sha256(bt/'fit.json'), prepared=PREPARED,
                wrapper=sha256(Path(__file__)), plan=spec, command=cmd)
    return conf, frozen, manifest


def run(root,new,a,frozen,manifest):
    dest = new/'runs'/NAME
    folder = new/'pending'/NAME
    spec,cmd = a['plan'],a['command']
    require(platform.node().split('.')[0]==HOST and not dest.exists() and not folder.exists() and
            not (root/'runs'/NAME).exists() and sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'],
            'Not a clean, authorized independent MT44')
    stamp = p.stamps(root,manifest)
    mem = p.scale.hardware(spec, frozen['capacity'])
    if mem['util_pct'] or mem['gpu_free_mib']!=20010 or subprocess.check_output(
            ['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise SystemExit(75)
    folder.mkdir()
    save(folder/'plan.json',spec)
    save(folder/'command.json',cmd)
    print('LAUNCH',HOST,folder,flush=True)
    begin = time.perf_counter()
    with (folder/'train.log').open('xb') as out,(folder/'train.stderr').open('xb') as err:
        subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                       cwd=folder,stdout=out,stderr=err,check=True)
    wall = time.perf_counter()-begin
    record = p.metrics(folder,'MT')
    files = p.digests(folder)
    require(stamp==p.stamps(root,manifest) and all(f'epoch-{i}.loupf' in files for i in range(25)) and
            files['epoch-24.loupf']==files['final.loupf'],'Wrong input, trajectory or terminal')
    mem['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.json',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=mem,inputs=stamp))
    folder.rename(dest)
    print('READY',dest,files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def publish(root,new,a,seal):
    dest = new/'runs'/NAME
    require((new/'leeloo.exit').read_text().strip()=='0','Missing successful new guard')
    fit = sp.load(dest/'fit.json')
    require(sp.load(dest/'plan.json')==a['plan'] and sp.load(dest/'command.json')==a['command'] and
            all(sha256(dest/k)==v for k,v in fit['files'].items()),'Broken independent evidence')
    p.metrics(dest,'MT')
    record = dict(amendment=seal, status='admitted; partial attempt excluded', fit_sha256=sha256(dest/'fit.json'),
                  final=fit['final'], idle=sha256(new/'leeloo.idle'), guard=sha256(new/'leeloo.log'))
    save(new/'disposition.json',record)
    (root/'runs'/NAME).symlink_to(dest,target_is_directory=True)
    print('PUBLISHED',sha256(new/'disposition.json'),fit['final'])


if __name__=='__main__':
    op, *args = sys.argv[1:]
    new = Path.cwd()
    require(new.name=='loup-f3r-p-e24-new44','Wrong sibling')
    root = new.parent/'loup-f3r-p-e24'
    a,frozen,manifest = admission(root,new)
    if op=='prepare':
        require(not (new/'amendment.json').exists(),'Already admitted')
        save(new/'amendment.json',a)
        print('PREPARED',sha256(new/'amendment.json'),a['wrapper'])
    else:
        seal, = args
        require(p.g.checked(new/'amendment.json',seal)==a,'Changed authorization')
        if op=='run':
            run(root,new,a,frozen,manifest)
        elif op=='publish':
            publish(root,new,a,seal)
        else:
            raise ValueError(op)
