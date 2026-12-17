#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One fixed full-pool B0/P pair per guarded workstation. No model selection."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import time

import numpy as np

import pilot_b0
from screen import BASE, HEADS, digests, fields, freeze, save, sha256
from curve_fit import require

PIN = '27631295837f4ecd09a4d9ff91a757e8063f4026'
SOURCE = '25b5b04479563cd288c121c3a091921fe30d5c3a326fd7f32ec7bfb6c8344382'
STATIONS = {'coraline': (86, 42, ('B0','P')), 'leto': (89, 43, ('P','B0')),
            'leeloo': (89, 44, ('B0','P')), 'trillian': (86, 42, ('B0-repeat',))}
N = 721767
HORIZONS = (24, 100)
E24_RUNNER = '2e167e577677402d49dd93c740b7d2157fd93e5abcaf90b4c1b4e47ac4e039cb'
E24_RECEIPT = 'e4e9a71555b77b1aeb085c5ece1950578a1229d8598a17150e07bd0e5159e8ec'
DRAW = BASE['exposure']['per_epoch']
BATCH = BASE['exposure']['batch']
UPDATES = DRAW // BATCH
WORK = ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')


def load(path):
    return json.loads(path.read_text())


def payload(path, site):
    count = N + 964*site
    offset = path.stat().st_size - 16*count
    version = 42 if site else 35
    with path.open('rb') as f:
        require(f.read(12) == struct.pack('<8sI',f'LOUPFV{version}'.encode(),version), 'Wrong format')
        f.seek(offset-4)
        require(struct.unpack('<i',f.read(4))[0] == count, 'Wrong checkpoint width')
    weights = np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(2,count))
    require(np.isfinite(weights).all(), 'Nonfinite trained weights')
    result = dict(shared=[hashlib.sha256(row[:N]).hexdigest() for row in weights])
    if site:
        result.update(extra=[hashlib.sha256(row[N:]).hexdigest() for row in weights],
                      amplitudes=weights[:,N:N+4].tolist())
    return result


def stations(epochs):
    require(epochs in HORIZONS, 'Unknown training budget')
    return {h:v for h,v in STATIONS.items() if epochs == 24 or len(v[2]) == 2}


def reference():
    doc = Path(__file__).resolve().parents[2]/'docs/loup_f3r'
    path = doc/'pretrain_e24.json'
    require(sha256(path) == E24_RECEIPT, 'Wrong E24 ledger')
    receipt = load(path)
    table = doc/'pretrain_e24.csv'
    require(sha256(table) == receipt['table_sha256'], 'Wrong E24 curves')
    return receipt['fits'], table


def recipe(cache, trainer, arm, seed, data, epochs=24):
    args = pilot_b0.commands(cache, cache, data)['train']
    args[0] = str(trainer)
    args[args.index('--seed')+1] = str(seed)
    args[args.index('--epochs')+1] = str(epochs)
    return [*args,'--site-joint',str(int(arm=='P')),'--save-epochs','epoch-']


def metrics(folder, arm, epochs=24):
    text = (folder/'train.log').read_text()
    site = arm == 'P'
    require(all(t in text for t in (
        '[Mode] fresh training', '[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0',
        '[Balance] low_head=matpes base=315282 eligible=132602 replay=65536 tail_head=omat24 protected=229325 other=438433',
        f'params={N+964*site} | train=2019167 valid=1024 test=0',
        '[S2] Bond joint=0', '[S2] Scalar joint=0', f'[S1] Site joint={int(site)}',
        f'[Budget] pair_context=0 message_pass=0 epoch_samples={DRAW} updates={UPDATES*epochs}',
        '[Checkpoint] Saved final.loupf [OK]')), 'Incorrect recipe or incomplete fit')
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    heads = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in heads] == [(h,'512') for h in HEADS]*(epochs+1),'Incomplete validation')
    def valid(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in heads[2*i:2*i+2]}
    work, draws = fields(text,'Work'), fields(text,'Draw')
    require(len(work) == epochs,'Missing epochs')
    curve = []
    for i, (w,d,(e,loss)) in enumerate(zip(work,draws,losses,strict=True),1):
        row = {k:int(w[k]) for k in WORK}
        require(int(e) == int(d['epoch']) == row['epoch'] == i and row['updates'] == i*UPDATES
                and row['structures'] == i*DRAW and row['s1_edges'] == row['s2_edges'] > 0
                and row['tail_edges'] == 0 and float(w['train_s']) > (curve[-1]['train_s'] if curve else 0),
                'Wrong work counters')
        row.update(draw=d['hash'],train_s=float(w['train_s']),loss=float(loss),valid=valid(i))
        curve.append(row)
    init,final = (payload(folder/f,site) for f in ('epoch-0.loupf','final.loupf'))
    if site:
        require(np.all(np.asarray(init['amplitudes']) == np.array([.2,-.2,.2,-.2],dtype=np.float32))
                and init['extra'][1] != final['extra'][1], 'Inactive pre-P14 joint')
    return dict(init=init,terminal=final,initial_valid=valid(0),curve=curve)


def compare(a,b):
    require(a['init']['shared'] == b['init']['shared'],'Different live or EMA initialization')
    require(all(x[k] == y[k] for x,y in zip(a['curve'],b['curve'],strict=True) for k in (*WORK,'draw')),
            'Unmatched epoch exposure')


def match_recipe(previous, argv, binaries):
    expected = previous['command'].copy()
    expected[expected.index('--epochs')+1] = '100'
    require(argv[1:] == expected[1:] and binaries == previous['plan']['binaries'],
            'Changed E24 command or binary')


def fit(root, epochs=24):
    host = platform.node().split('.')[0]
    sm, seed, order = stations(epochs)[host]
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap',
                                   '--format=csv,noheader'],text=True).strip()
    require(gpu.endswith('8.6' if sm == 86 else '8.9'),'Unexpected GPU')
    cache = root.parent
    prev = cache/'loup-f3r-v42'
    info = load(prev/'build.json')
    require(info['pin'] == PIN and info['archive'] == sha256(prev/'source.tar') == SOURCE,'Wrong native source')
    tools = (root/'src86' if sm == 86 else prev/'native')/'tools/loup_f_gate1/bin'
    trainer = tools/'loup_f_train'
    manifest = { (root/path).resolve():digest for digest,path in
                 (line.split() for line in (root/'binaries.sha256').read_text().splitlines()) }
    binaries = {name:sha256(tools/name) for name in ('loup_f_train','loup_f_forces')}
    require(all(sha == manifest[(tools/name).resolve()] for name,sha in binaries.items()),'Executable changed')
    if sm == 89:
        require(binaries == info['binaries'],'Wrong sm89 executable')
    first = None
    for arm in order:
        data = freeze('args',str(cache))
        require(data == load(root/'frozen.json'), 'Changed TRAIN or validation recipe')
        folder = root/'runs'/f'{arm}-{seed}'
        argv = recipe(cache,trainer,arm,seed,data,epochs)
        if epochs == 100:
            match_recipe(reference()[0][folder.name],argv,binaries)
        folder.mkdir()
        save(folder/'command.json',argv)
        save(folder/'plan.json',dict(md=PIN,source=SOURCE,host=host,gpu=gpu,sm=sm,seed=seed,arm=arm,
                                     binaries=binaries,frozen=sha256(root/'frozen.json'),runner=sha256(Path(__file__))))
        print('LAUNCH',folder,*argv,flush=True)
        start = time.perf_counter()
        with (folder/'train.log').open('x') as out, (folder/'train.stderr').open('x') as err:
            with subprocess.Popen(['stdbuf','-oL',*argv],cwd=folder,stdout=subprocess.PIPE,stderr=err,text=True) as proc:
                for line in proc.stdout:
                    out.write(line)
                    if line.startswith(('[Work]','Config:')):
                        out.flush()
                        print(folder.name,line.rstrip(),flush=True)
            require(proc.returncode == 0, f'Native training failed: {proc.returncode}')
        wall = time.perf_counter()-start
        record = metrics(folder,arm,epochs)
        if first:
            compare(first,record)
        else:
            first = record
        files = digests(folder)
        require(all(f'epoch-{i}.loupf' in files for i in range(epochs+1)) and
                files[f'epoch-{epochs}.loupf'] == files['final.loupf'],'Missing epoch or terminal mismatch')
        save(folder/'fit.tmp',dict(wall_s=wall,final=files['final.loupf'],files=files))
        (folder/'fit.tmp').replace(folder/'fit.json')
        print('READY',folder/'final.loupf',files['final.loupf'],wall,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--epochs',type=int,choices=HORIZONS,default=24)
    args = cli.parse_args()
    fit(args.root.resolve(),args.epochs)
