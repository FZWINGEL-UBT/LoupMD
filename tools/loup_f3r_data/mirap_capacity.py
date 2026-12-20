# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only MT admission: sealed M5 bytes, signed T order, one CSR, S12 mask."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HOME = Path('/mnt/homes/zwingel')
PROOF = HOME/'loup-f3r-rotate-proof'
G = HOME/'loup-f3r-curated-v1'
M5 = HOME/'loup-f3r-scale-v1'
OUT = HOME/'loup-f3r-mt-census'
PIN = 'c452fdd243c3c8a7a89e182a4a86b2d296d940f1103c810d265804ec077b0071'
AUDIT = 'c9cb18d9e7092918bcd02e61b12bb973bd17ed2988307c2e79558701926228cf'
BT = {24:'02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5',
      72:'d8ccabe99587733bafa4ed5e77a774c88839d50b279fb3845209499d2b90753b'}
MT24 = '98ad127eaf5490a487b411ec54611456c0de78321f14c9eba59ef510be0c8b23'
CENSUS24 = '298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03'
FILES = ('matpes.xyz','ordinary.xyz','add3.xyz','add5.xyz','protected.xyz')
SEEDS = (42,43,44)
GIB = 1 << 30
SRC = Path(__file__).resolve().with_suffix('.cpp')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while data := f.read(1<<20):
            h.update(data)
    return h.hexdigest()


def checked(path,digest):
    require(HOME in path.resolve(strict=True).parents and sha(path)==digest,('identity',path))
    return path


def read(path,digest):
    return json.loads(checked(path,digest).read_text())


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def free_memory():
    # Same physical-memory/cgroup-v2 admission as the scale runner. No swap.
    available, = (int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()
                  if r.startswith('MemAvailable:'))
    base = Path('/sys/fs/cgroup')
    for r in Path('/proc/self/cgroup').read_text().splitlines():
        if r.startswith('0::'):
            path = base/r[3:].lstrip('/')
            while path!=base:
                maximum = path/'memory.max'
                if maximum.exists() and (limit:=maximum.read_text().strip())!='max':
                    available = min(available,int(limit)-int((path/'memory.current').read_text()))
                path = path.parent
    return available


def inputs(horizon):
    proof = read(PROOF/'proof.json',PIN)
    audit = read(HOME/'loup-f3r-rotate-audit-v1/audit.json',AUDIT)
    old = read(HOME/f'loup-f3r-rotate-e{horizon}/results/rotate_e{horizon}.json',BT[horizon])
    require(audit['preflight_sha256']==old['proof']==PIN and audit['orders']==proof['orders'] and
            old['release']==proof['release']==audit['manifest_sha256'] and old['epochs']==horizon and
            old['boundary']==AUDIT and old['draw']==proof['draw'],'prior study')
    m = read(M5/'manifest.json',proof['release'])
    require(m['tiers']['5M']['omat_order']==list(FILES[1:]),'wrong M5 order')
    checked(G/'index.csv',audit['independent_inputs']['curated'])
    checked(M5/'index.csv',audit['independent_inputs']['index'])
    checked(PROOF/'tools/loup_f_gate1/common/extxyz_dataset.hpp',proof['headers']['common/extxyz_dataset.hpp'])
    for seed in SEEDS:
        name = f'T-{seed}.bin'
        checked(PROOF/name,proof['orders'][name])
        argv = old['fits'][f'BT-{seed}']['command']
        for flag,value in {'--batch':256,'--force-sites':12,'--wE':1,'--wF':20,'--wS':100,'--epochs':horizon,
                           '--epoch-samples':1048576,'--parent-draw':'rotate','--seed':seed}.items():
            require(argv.count(flag)==1 and argv[argv.index(flag)+1]==str(value),flag)
        require('--force-huber' not in argv and '--head-weight' not in argv,'unexpected loss scaling')
    files = {name:m['files'][name] for name in FILES}
    for name,pin in files.items():
        checked(M5/name,pin['sha256'])
    return proof,audit,files,old


def reconcile(work,proof,audit,files,horizon):
    historical = {Path(r['path']).name:r for r in table(checked(PROOF/'capacity.csv',proof['census']))}
    blocks = table(work/'blocks.csv')
    require(tuple(r['file'] for r in blocks)==FILES,'wrong native blocks')
    for r in blocks:
        base = historical[r['file']]
        for key in ('frames','atoms','edges','frame_bytes'):
            require(r[key]==base[key],(r['file'],key))
        for k in r.keys()-{'file'}:
            r[k] = int(r[k])
        require(r['frames']==files[r['file']]['frames'] and r['angular_edges']<r['edges']<r['s1_edges'],r['file'])
    control = [r for r in table(checked(PROOF/'rotate_draw.csv',proof['draw']))
               if r['mode']=='T' and int(r['epoch'])<=horizon]
    epochs = table(work/'epochs.csv')
    ids = [(str(s),str(e)) for s in SEEDS for e in range(1,horizon+1)]
    require([(r['seed'],r['epoch']) for r in epochs]==ids and len(control)==len(ids),'seed/epoch order')
    for r,old in zip(epochs,control):
        for k in old.keys()-{'mode','unique_ordinary_parents'}:
            require(r[k]==old[k],(r['seed'],r['epoch'],k))
        for k in r.keys()-{'draw','uid_fnv','parent_fnv','low_fnv','slot_fnv'}:
            r[k] = float(r[k]) if k in ('sum_w','sum_nw') else int(r[k])
        require(r['angular_edges']<r['edges']<r['s1_edges'] and r['s2_edges']==r['max_batch_s2_edges']==0,
                'two physical lists or wrong cutoff')
    dose = table(work/'dose.csv')
    ledger = [r for r in table(checked(PROOF/'rotate_uptake.csv',proof['uptake']))
              if r['mode']=='T' and int(r['epoch'])<=horizon]
    require(len(dose)==len(ledger)==6*len(ids),'missing force strata')
    # No tolerance: compare every per-epoch block in the original reduction
    # order, then reproduce the independent auditor's endpoint aggregation.
    totals = {}
    for r,old in zip(dose,ledger):
        require(all(v==old[k] for k,v in r.items()),('force stratum',r,old))
        accum = totals.setdefault(r['seed'],{}).setdefault(r['block'],dict(sum_w=0.,sum_nw=0.))
        for k in accum:
            accum[k] += float(r[k])
            if r['epoch'] in ('24','72'):
                expected = audit['exposures'][f"T-{r['seed']}"][r['epoch']]['blocks'][r['block']]
                require(accum[k]==expected[k],('force block',k,r))
    return blocks,epochs


def _match_fit(rows,fit,arm,stem):
    """Match signed terminal work fields only, never scores or predictions."""
    path = Path(fit['root'])/'results'/f'{stem}.csv'
    ledger = [r for r in table(checked(path,fit['table_sha256'])) if r['arm']==arm]
    require(len(ledger)==len(rows),'incomplete terminal work table')
    for r,old in zip(rows,ledger):
        expected = {k:r[k] for k in ('seed','epoch','atoms','draw','uid_fnv','parent_fnv','low_fnv','slot_fnv')}
        expected.update(mode='T',structures=r['epoch']*1048576,updates=r['epoch']*4096,tail_edges=0)
        if arm=='BT':
            expected.update(s1_edges=r['edges'],s2_edges=r['edges'])
        else:
            expected.update({k:r[k] for k in ('s1_edges','s2_edges','angular_edges','radial_fp32','angular_fp32')})
        for key,value in expected.items():
            require(old[key]==str(value),(arm,r['seed'],r['epoch'],key))


def _bind_h72(report,bt):
    prefix = read(OUT/'census.json',CENSUS24)
    mt = read(HOME/'loup-f3r-mt-e24/results/mt_e24.json',MT24)
    require(mt['graph']==CENSUS24 and mt['proof']==PIN and mt['release']==bt['release'] and
            mt['boundary']==bt['boundary'] and mt['draw']==bt['draw'],'unpaired archived fits')
    for key in ('eligible_sha256','eligible_fnv','eligible_frames','eligible_atoms','s12','train_frames','train_atoms',
                'orders','files','force','proof_sha256','header_sha256','rotation_audit_sha256','release_sha256'):
        require(report[key]==prefix[key],('MT24 changed',key))
    build = mt['build']
    native = Path(build['package'])
    checked(native/'source.tar',build['archive'])
    checked(native/'sha256sums',build['sha256sums'])
    for arch in ('src86','src89'):
        for name,digest in build['headers'].items():
            checked(native/arch/'tools/loup_f_gate1'/name,digest)
    starts = {}
    for seed in SEEDS:
        fit = mt['fits'][f'MT-{seed}']
        require(fit['support_fnv']==report['eligible_fnv'],'normalization population drift')
        checked(Path(mt['root'])/f'runs/MT-{seed}/epoch-0.loupf',fit['initial'])
        starts[str(seed)] = dict(initial=fit['initial'],s12_sha256=fit['header']['s12_sha256'])
    rows = report['epochs']
    first = [r for r in rows if r['epoch']<=24]
    require(first==prefix['epochs'],'MT E24 exposure prefix changed')
    _match_fit(first,mt,'MT','mt_e24')
    _match_fit(rows,bt,'BT','rotate_e72')
    # Parent and mandatory slots repeat at period 24. Sibling rotation never
    # restarts there: reconcile the actual draw stream rather than tiling E24.
    changed = 0
    for i,r in enumerate(rows):
        if r['epoch']<=24:
            continue
        earlier = rows[i-24]
        for key in ('seed','parent_fnv','slot_fnv','low_fnv'):
            require(r[key]==earlier[key],('period drift',r['seed'],r['epoch'],key))
        changed += r['draw']!=earlier['draw'] and r['uid_fnv']!=earlier['uid_fnv']
    report.update(horizon=72,previous_census_sha256=CENSUS24,mt_e24_sha256=MT24,
                  previous_starts=starts,changed_vs_previous_period=changed,
                  native={k:build[k] for k in ('pin','archive','sha256sums','headers','qa')},
                  mt_e24_table_sha256=mt['table_sha256'],bt_e72_table_sha256=bt['table_sha256'])


def capacity(blocks,epochs,s12,prior):
    # Insertion order and libstdc++ vector growth follow the pinned training reader.
    n = cap = 0
    for r in blocks:
        if cap<n+r['frames']:
            cap = n+max(n,r['frames'])
        n += r['frames']
    require(n==5000000 and cap==prior['frame_capacity'],'wrong allocation order')
    heap = sum(r['heap_bytes'] for r in blocks)
    csr = sum(r['csr_bytes'] for r in blocks)
    resident = cap*prior['frame_bytes'] + heap + csr
    host = resident + prior['parent_allowance_bytes']
    maximum = {k:max(r[k] for r in epochs) for k in epochs[0] if k.startswith('max_batch_')}
    # Conservative separate high waters, not simultaneous observations or an
    # end-to-end CUDA peak. Include the ascending S12 pass before the first epoch.
    b = 256*3//2+8
    sites = max(maximum['max_batch_atoms'],s12['max_batch_atoms'])*3//2+64
    edges = max(maximum['max_batch_s1_edges'],s12['max_batch_s1_edges'])*3//2+256
    # Disabled packet/tail each keep one dummy DevBatch slot, never a graph.
    variable = (6648+28)*sites+(288040+60)*b+24*(edges+2)
    return dict(**maximum,frame_capacity=cap,frame_bytes=prior['frame_bytes'],heap_bytes=heap,csr_bytes=csr,
                resident_bytes=resident,parent_allowance_bytes=prior['parent_allowance_bytes'],host_bytes=host,
                min_available_gib=math.ceil(1.15*host/GIB)+24,variable_device_bound_bytes=variable,
                optimizer_allowance_bytes=64<<20,
                device_capacity=dict(frames=b,atoms=sites,s1_edges=edges,s2_edges=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,choices=tuple(BT),default=24)
    horizon = parser.parse_args().epochs
    dest = OUT if horizon==24 else HOME/'loup-f3r-mt-census-72'
    free = free_memory()
    require(not dest.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sys.byteorder=='little' and
            os.environ.get('OMP_NUM_THREADS')=='8' and HOME in Path(os.environ['TMPDIR']).resolve().parents and
            free>=32*GIB and os.getloadavg()[0]+8<=len(os.sched_getaffinity(0)),'CPU admission')
    proof,audit,files,old = inputs(horizon)
    flags = ['g++','-std=c++17','-O3','-ffp-contract=off','-pthread','-fopenmp','-D__host__=',
             '-D__device__=','-D__forceinline__=inline','-I'+str(PROOF/'tools/loup_f_gate1')]
    with TemporaryDirectory() as work:
        work = Path(work)
        subprocess.run([*flags,SRC,'-o','measure'],cwd=work,check=True)
        result = subprocess.check_output(['./measure',G,M5,PROOF,str(horizon)],cwd=work,text=True)
        count,atoms,fnv,s1,angular,pn,pe,pa = result.split()
        require((int(count),int(atoms))==(4681912,63427548) and (work/'eligible.bin').stat().st_size==4*int(count),
                'S12 coverage')
        s12 = dict(s1_edges=int(s1),angular_edges=int(angular),max_batch_atoms=int(pn),max_batch_s1_edges=int(pe),
                   max_batch_angular_edges=int(pa),batch=256,order='ascending TRAIN ordinal, unweighted, unique')
        blocks,epochs = reconcile(work,proof,audit,files,horizon)
        report = dict(scope='MIRAP-S TRAIN geometry and T exposure only; no new fit or validation scoring',
                      force_strata=dict(rows=len(epochs)*6,matched_ledger_sha256=proof['uptake'],
                                        projection_sha256=sha(work/'dose.csv')),
                      proof_sha256=PIN,rotation_audit_sha256=AUDIT,prior_fit_sha256=BT[horizon],release_sha256=proof['release'],
                      sources={p.name:sha(p) for p in (SRC,SRC.with_suffix('.py'))},
                      header_sha256=proof['headers']['common/extxyz_dataset.hpp'],flags=flags,
                      compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                      host_available_bytes=free,files=files,orders={k:v for k,v in proof['orders'].items() if k.startswith('T-')},
                      train_frames=sum(r['frames'] for r in blocks),train_atoms=sum(r['atoms'] for r in blocks),
                      eligible_frames=int(count),eligible_atoms=int(atoms),eligible_fnv=fnv,
                      eligible_sha256=sha(work/'eligible.bin'),s12=s12,blocks=blocks,epochs=epochs,
                      force=dict(wF=20,force_sites=12,components=36,head_weight=1,frame_weight_applications=1),
                      capacity=capacity(blocks,epochs,s12,proof['capacity']))
        require(report['train_atoms']==67536061,'incomplete TRAIN population')
        if horizon==72:
            _bind_h72(report,old)
            print('Changed vs previous period:',report['changed_vs_previous_period'])
        target = work/'census.json'
        target.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        dest.mkdir()
        target.rename(dest/target.name)
        print('CENSUS',sha(dest/target.name),fnv,s12,report['capacity'])
        for r in epochs[horizon-1::horizon]:
            print(f'E{horizon}',r)


if __name__=='__main__':
    main()
