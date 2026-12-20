#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-S (arXiv:2612.16718, Table S2) on the frozen RT/BT/CT rotation."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import platform
import re
import struct
import subprocess
import tarfile
import time

import numpy as np

import ct
from ct import HEADS, STATIONS, digests, fields, g, pre, r, require, save, sha256, sp

CT = '75d038d5737ae6912d6b8259a2f436a6565ccd99c4905291d998db92d6afffe0'
GRAPH = '298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03'
QA = 'c6399819488b5cbcc77cd21a4115d57438512584687b9f93563d6576ae610671'
COUNT = 345926
# V46 flat offsets. Keep each head separate even though W,V both start at zero (Eq. S14).
BLOCKS = dict(radial_G=0, radial_L=144, radial_gamma=180, radial_beta=1508, radial_u=2836,
              angular_G=8148, angular_L=8220, angular_gamma=8256, angular_beta=8920, angular_u=9584,
              M1=12240, M2=12304, M3=12340, V1=12356, V2=12372, V3=12384, embedding=12388,
              gate_embedding=15044, gate_w1=16372, gate_b1=16884, gate_w2=16916, gate_b2=17172,
              hidden1=17180, bias1=171804, hidden2=172828, bias2=303900,
              w0=304924, w1=315548, v0=326172, v1=336049)


def history(root):
    prior, signed = ct.reference(root)
    _, manifest, _, old = pre.approved(prior, signed['prepared'])
    archive = root.parent/'loup-f3r-ct-e24'
    control = g.checked(archive/'results/ct_e24.json', CT)
    require(root.name=='loup-f3r-mt-e24' and control['prior']==ct.PRIOR and
            sha256(archive/'results/ct_e24.csv')==control['table_sha256'] and
            (root/'rotate_draw.csv').samefile(prior/'rotate_draw.csv'), 'Wrong historical release')
    references, commands = {}, {}
    for host, (seed, _) in STATIONS.items():
        item = control['fits'][f'CT-{seed}']
        cfg = item['plan']
        rt, bt = (signed['fits'][f'{arm}-{seed}'] for arm in ('RT', 'BT'))
        require(old['runner']==sha256(Path(r.__file__)) and old['preflight']==sha256(Path(pre.__file__)) and
                cfg['runner']==sha256(Path(ct.__file__)) and cfg['host']==host and
                cfg['gpu']==rt['plan']['gpu']==bt['plan']['gpu'] and
                cfg['initial_G']==sha256(r.anchor(root, seed))==rt['initial'] and
                bt['command']==[*rt['command'], '--ace-backbone', '1'] and
                item['command'][1:]==[*bt['command'][1:], '--ace-high', '1'], 'Different controls or readers')
        exe = root/Path(rt['command'][0]).relative_to(prior)
        commands[f'MT-{seed}'] = [str(exe), *rt['command'][1:], '--mirap-s', '1']
        folder = archive/'runs'/f'CT-{seed}'
        files = g.checked(folder/'fit.json', item['fit_sha256'])['files']
        require(all(sha256(folder/k)==files[k] for k in ('plan.json','train.log','command.json',
                'epoch-0.loupf','final.loupf')), 'Changed CT artifacts')
        refs = ct.controls(root, signed, seed)
        refs['CT'] = ct.read_record(folder, signed, refs['BT'])
        references[seed] = {k:v['curve'] for k,v in refs.items()}
    return signed, manifest, old, references, commands


def census(root, digest, old, refs):
    graph = g.checked(root/'census.json', digest)
    cap = graph['capacity']
    require(digest==GRAPH and graph['prior_fit_sha256']==ct.PRIOR and graph['proof_sha256']==old['proof'] and
            graph['rotation_audit_sha256']==old['boundary'] and graph['release_sha256']==old['release'] and
            graph['s12']['batch']==256 and graph['eligible_frames']==4681912 and
            graph['eligible_atoms']==63427548 and graph['train_frames']==5000000 and
            cap['min_available_gib']*sp.GIB>cap['host_bytes']>0 and cap['max_batch_s2_edges']==0 and
            0<cap['variable_device_bound_bytes']+cap['optimizer_allowance_bytes']<14336*2**20 and
            len(graph['epochs'])==72, 'Wrong census, support or memory limit')
    for seed, curves in refs.items():
        prev = 0
        for row, work in zip((v for v in graph['epochs'] if v['seed']==seed), curves['CT'], strict=True):
            require(all(row[k]==work[k] for k in ('epoch','atoms','draw','uid_fnv','parent_fnv','low_fnv','slot_fnv'))
                    and row['s2_edges']==0 and prev<row['angular_edges']<row['edges']==work['s1_edges']<row['s1_edges'],
                    'Inconsistent T stream or 5/5.2/6 Å census')
            prev = row['angular_edges']
    return graph


def model(path, anchor, initial):
    header = g.header(anchor)
    with anchor.open('rb') as src, path.open('rb') as f:
        require(f.read(16)==struct.pack('<8sII', b'LOUPFV46', 46, 2624), 'Not V46')
        cfg = f.read(2624)
        src.seek(16)
        require(cfg[:340]==src.read(340) and struct.unpack_from('<i', cfg, 2616)==(1,), 'Wrong vocabulary or preset')
        src.seek(16+2592)
        n = anchor.stat().st_size-src.tell()-4-16*r.N
        require(f.read(n)==src.read(n), 'Changed head order, weights or E0')
        stats = np.frombuffer(f.read(238*8), dtype='<f8')
        require(stats.size==238 and np.isfinite(stats).all() and (stats[119:]>0).all() and
                f.read(4)==struct.pack('<i', COUNT) and path.stat().st_size==f.tell()+16*COUNT, 'Bad S12 or width')
        params = np.memmap(path, mode='r', dtype='<f8', offset=f.tell(), shape=(2,COUNT))
    header.update(config_sha256=hashlib.sha256(cfg).hexdigest(), s12_sha256=hashlib.sha256(stats).hexdigest())
    require(np.isfinite(params).all(), 'Nonfinite V46 weights')
    if initial:
        require(not params[:,BLOCKS['w0']:].any() and np.array_equal(*params), 'Nonzero readout or unpaired EMA')
    ends = [*list(BLOCKS.values())[1:], COUNT]
    hashes = {k:[hashlib.sha256(row[a:b]).hexdigest() for row in params]
              for (k,a),b in zip(BLOCKS.items(), ends, strict=True)}
    hashes['params'] = [hashlib.sha256(row).hexdigest() for row in params]
    return header, hashes


def _starts(root, pkg):
    qa = g.checked(pkg/'qa/init.json', QA)
    starts = {}
    for seed,_ in STATIONS.values():
        item = qa[str(seed)]
        folder = pkg/'qa'/('M' if seed==42 else f'seed{seed}')
        initial, final = folder/'epoch-0.loupf', folder/'final.loupf'
        header, init = model(initial, r.anchor(root, seed), True)
        end, trained = model(final, r.anchor(root, seed), False)
        require(item['seed']==seed and item['heads']==list(HEADS) and header==end and
                item['sha']==sha256(initial) and item['trained']==sha256(final) and
                header['config_sha256']==item['cfg'] and init['params']==[item['param']]*2,
                'Wrong V46 QA seed, metadata or parameters')
        # Only the 32-update smoke tests every block. The shorter starts have two updates:
        # zero initial W/V, then still-identical experts give zero softmax adjoint.
        if seed==42:
            require(all(init[k][i]!=trained[k][i] for k in BLOCKS for i in range(2)), 'Idle 32-step QA block')
        starts[str(seed)] = dict(config=item['cfg'], param=item['param'], qa=item['sha'])
    require(len({v['param'] for v in starts.values()})==3, 'Duplicate scratch starts')
    return starts


def package(root, pin, sums, old):
    pkg = root.parent/'loup-f3r-kernel/mirap46'
    archive = root/'source.tar'
    require(archive.samefile(pkg/'source.tar') and sha256(pkg/'sha256sums')==sums, 'Wrong native package')
    hashes = {k:v for v,k in (row.split() for row in (pkg/'sha256sums').read_text().splitlines())}
    proof = g.checked(root.parent/pre.cpu.ROOT/'proof.json', old['proof'])
    with tarfile.open(archive, 'r:') as tar:
        require(re.fullmatch('[a-f0-9]{40}',pin) and tar.pax_headers.get('comment')==pin and
                sha256(archive)==hashes['source.tar'], 'Wrong V46 pin')
        # V46 adds Vocab statistics and read-only parent membership. Bind both compiled
        # trees to the new headers; retain the old rollout as the independent oracle.
        headers = {k:hashlib.sha256(tar.extractfile(str(pre.GATE/k)).read()).hexdigest()
                   for k in proof['headers']}
    require(hashes['qa/init.json']==QA, 'Unapproved scratch initialization release')
    builds = {}
    for sm in (86,89):
        src = root/f'src{sm}'
        require(src.samefile(pkg/src.name) and all(sha256(src/pre.GATE/k)==v for k,v in headers.items()),
                'Changed native T parser')
        paths = [pre.GATE/'bin'/k for k in g.angular.TARGETS]+[Path(f'build/loup_f_md/sm_{sm}/loup_f_md')]
        files = {path.name:sha256(src/path) for path in paths}
        require(all(files[path.name]==hashes[(Path(src.name)/path).as_posix()] for path in paths), 'Changed binary')
        builds[str(sm)] = dict(md=files.pop('loup_f_md'), binaries=files)
    return dict(pin=pin, archive=hashes['source.tar'], package=str(pkg), sha256sums=sums, builds=builds,
                headers=headers, qa=QA, starts=_starts(root, pkg))


def read_record(folder, ref, graph, start):
    root = folder.parents[1]
    cfg = sp.load(folder/'plan.json')
    seed = cfg['seed']
    anchor = r.anchor(root, seed)
    require(folder.name==f'MT-{seed}' and cfg['arm']=='MT' and cfg['initial_G']==sha256(anchor), 'Wrong MT seed')
    header, init = model(folder/'epoch-0.loupf', anchor, True)
    last, terminal = model(folder/'final.loupf', anchor, False)
    require(header==last and header['config_sha256']==start['config'] and init['params']==[start['param']]*2 and
            all(init[k][i]!=terminal[k][i] for k in init for i in range(2)), 'Drifted S12, wrong init or idle block')
    text = (folder/'train.log').read_text()
    require(all(token in text for token in (g.BALANCE, f'Loaded checkpoint {anchor} ', '[S1] MIRAP-S=1',
        f'params={COUNT} | train=5000000 valid=1024 test=0', '[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0', '[Checkpoint] Saved final.loupf [OK]',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Parent] mode=rotate anchor=1474560 parents=1474556 eligible=4137311 excluded=318088 period=24')),
        'Wrong MIRAP-S training setup')
    norm, = fields(text, 'MIRAP')
    seconds = float(norm['normalization_s'])
    require(0<seconds<math.inf and norm['hash']==graph['eligible_fnv'] and int(norm['frames'])==graph['eligible_frames']
            and int(norm['atoms'])==graph['eligible_atoms'], 'S12 included excluded or repeated frames')
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)], 'Wrong MT snapshots')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(v[0],v[4]) for v in valid]==[(h,'512') for h in HEADS]*25 and
            all(0<=float(x)<math.inf for v in valid for x in v[1:4]), 'Missing or nonfinite MT monitor')
    def heads(i):
        return {v[0]:dict(zip('EFS',map(float,v[1:4]))) for v in valid[2*i:2*i+2]}
    geom = (v for v in graph['epochs'] if v['seed']==seed)
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for row, edges, w, d, p, (epoch,loss) in zip(ref, geom, fields(text,'Work'), fields(text,'Draw'),
                                               fields(text,'ParentDraw'), losses, strict=True):
        i = row['epoch']
        expected = {k:row[k] for k in ct.WORK}
        expected.update({k:edges[k] for k in ('s1_edges','s2_edges','angular_edges','radial_fp32','angular_fp32')})
        clock = float(w['train_s'])
        require(i==int(epoch)==int(d['epoch'])==int(p['epoch'])==edges['epoch'] and
                all(int(w[k])==expected[k] for k in g.train.WORK) and d['hash']==row['draw'] and
                p['parent']==row['parent_fnv'] and (curve[-1]['train_s'] if curve else 0)<clock<math.inf and
                0<=float(loss)<math.inf, f'Wrong T draw, graph, loss or clock E{i}')
        curve.append(dict(expected, loss=float(loss), train_s=clock, valid=heads(i)))
    return dict(header=header, init=init, terminal=terminal, initial_valid=heads(0), normalization_s=seconds,
                support_fnv=norm['hash'], curve=curve)


def metrics(folder, arm):
    require(arm=='MT', 'Not the MIRAP-S study')
    root = folder.parents[1]
    spec = sp.load(folder/'plan.json')
    seed = spec['seed']
    graph = g.checked(root/'census.json', spec['graph'])
    info = g.checked(root/'build.json', spec['build'])
    ref = ct.metrics(root.parent/'loup-f3r-ct-e24/runs'/f'CT-{seed}', 'CT')
    return read_record(folder, ref['curve'], graph, info['starts'][str(seed)])


def fit(folder, cmd, spec, manifest, graph, start, ref):
    root = folder.parents[1]
    stamp = r.stamps(root, manifest)
    sp.verify_data(root, manifest)
    require(sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'] and stamp==r.stamps(root, manifest),
            'Trainer or inputs changed')
    memory = r.scale.hardware(spec, graph['capacity'])
    if memory['util_pct'] or subprocess.check_output(
            ['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise SystemExit(75)
    folder.mkdir()
    save(folder/'plan.json',spec)
    save(folder/'command.json',cmd)
    print('LAUNCH', folder, flush=True)
    begin = time.perf_counter()
    with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
        subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                       cwd=folder,stdout=out,stderr=err,check=True)
    wall = time.perf_counter()-begin
    require(stamp==r.stamps(root, manifest), 'Inputs changed during fit')
    record = read_record(folder, ref, graph, start)
    files = digests(folder)
    require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
            files['epoch-24.loupf']==files['final.loupf'], 'Missing epoch or terminal mismatch')
    memory['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.tmp', dict(wall_s=wall, files=files, final=files['final.loupf'], memory=memory, inputs=stamp))
    (folder/'fit.tmp').replace(folder/'fit.json')
    print('READY',folder,files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    for action in ('history','prepare','fit','report'):
        parser = sub.add_parser(action)
        parser.add_argument('root',type=Path)
        if action=='prepare':
            for k in ('pin','sums','graph'):
                parser.add_argument(k)
        elif action!='history':
            parser.add_argument('prepared')
    args = cli.parse_args()
    root = args.root.resolve()
    signed, manifest, old, refs, commands = history(root)
    if args.operation=='history':
        for seed, curves in refs.items():
            print(seed, {k:v[-1]['train_s'] for k,v in curves.items()}, commands[f'MT-{seed}'])
        return
    prepare = args.operation=='prepare'
    if prepare:
        pin,sums,digest = args.pin,args.sums,args.graph
    else:
        plan = g.checked(root/'prepared.json', args.prepared)
        build = g.checked(root/'build.json', plan['build'])
        pin,sums,digest = build['pin'],build['sha256sums'],plan['graph']
    graph = census(root, digest, old, refs)
    info = package(root, pin, sums, old)
    frozen = g.checked(root.parent/'loup-f3r-rotate-e24/frozen.json', old['frozen'])
    frozen.update(backbone='M', orders={host:['MT'] for host in STATIONS})
    if prepare:
        sp.verify_data(root, manifest)
        save(root/'build.json', info)
        save(root/'frozen.json', frozen)
    p = dict(old, backbone='M', prior=ct.PRIOR, ct=CT, graph=digest, commands=commands, capacity=graph['capacity'],
             rotation=old['runner'], ct_runner=sha256(Path(ct.__file__)), runner=sha256(Path(__file__)),
             frozen=sha256(root/'frozen.json'), build=sha256(root/'build.json'))
    if prepare:
        save(root/'prepared.json', p)
        print('PREPARED',sha256(root/'prepared.json'))
        return
    require(p==plan and info==build and frozen==sp.load(root/'frozen.json'), 'Changed MT admission')
    hosts = [platform.node().split('.')[0]] if args.operation=='fit' else STATIONS
    if args.operation=='report':
        sp.verify_data(root, manifest)
    rows,fits,budgets,matched = [],{},{},{}
    for host in hosts:
        seed,_ = STATIONS[host]
        folder = root/'runs'/f'MT-{seed}'
        ref = signed['fits'][f'RT-{seed}']['plan']
        spec = dict(ref, md=pin, source=info['archive'], architecture='M', arm='MT', prepared=args.prepared,
                    binaries=info['builds'][str(ref['sm'])]['binaries'], **{k:p[k] for k in
                    ('prior','ct','graph','runner','rotation','ct_runner','frozen','build')})
        cmd = commands[folder.name]
        start = info['starts'][str(seed)]
        if args.operation=='fit':
            fit(folder, cmd, spec, manifest, graph, start, refs[seed]['CT'])
            return
        receipt = sp.load(folder/'fit.json')
        files,mem = receipt['files'],receipt['memory']
        require(spec==sp.load(folder/'plan.json') and cmd==sp.load(folder/'command.json') and
                receipt['final']==files['final.loupf']==files['epoch-24.loupf'] and
                all(sha256(folder/k)==v for k,v in files.items()),
                'Changed MT receipt')
        record = read_record(folder, refs[seed]['CT'], graph, start)
        curves = dict(refs[seed], MT=record.pop('curve'))
        require(receipt['wall_s']>=curves['MT'][-1]['train_s']+record['normalization_s'] and
                mem['peak_kib']==int((folder/'peak_kib').read_text())>0 and
                mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                mem['gpu_free_mib']>=14336 and mem['util_pct']==0, 'Unverified time or resources')
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        matched[seed] = r.scale.matched(curves, budgets[seed])
        print('BUDGET',seed,budgets[seed],matched[seed])
        fits[folder.name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
            log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,**record)
        for row in curves['MT']:
            rows.append(dict(arm='MT',architecture='M',mode='T',seed=seed,host=host,
                **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
    out = root/'results'
    out.mkdir()
    table = out/'mt_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(out/'mt_e24.json',dict(scope='MT only vs archived RT/BT/CT. Internal VALID only.',root=str(root),
        build=info,prepared=args.prepared,table_sha256=sha256(table),fits=fits,matched_time=matched,
        budget_s=budgets,**{k:p[k] for k in ('epochs','backbone','prior','ct','graph','control','release',
                                             'boundary','proof','draw','uptake','hist','curation')}))
    print('SIGNED',sha256(out/'mt_e24.json'))


if __name__=='__main__':
    main()
