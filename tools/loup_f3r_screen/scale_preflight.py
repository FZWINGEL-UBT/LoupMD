# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only release, memory, draw and uptake checks for nested V42 training."""

import csv
import math
from pathlib import Path
import subprocess

from ase.data import covalent_radii

import curated as g
from screen import BASE, HEADS, save, sha256

require, load = g.require, g.load
CURATION = 'f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6'
CONTROL = '235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199'
G_ARCHIVE = 'loup-f3r-curated-e24'
RELEASE = 'loup-f3r-scale-v1'
STATIONS = {'trillian':(42,('M5','M3')), 'leto':(43,('M3','M5')), 'leeloo':(44,('M5','M3'))}
SIZE = {'G':2019161,'M3':3000000,'M5':5000000}
FILES = {'matpes.xyz':315276,'ordinary.xyz':1474560,'add3.xyz':980839,
         'add5.xyz':2000000,'protected.xyz':229325}
DRAW = Path(__file__).with_name('scale_draw.cpp')
RUNNER = DRAW.with_name('scale.py')
GIB = 1 << 30


def inputs(arm):
    return [k for k in FILES if k!='add5.xyz' or arm=='M5']


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def control(root):
    g.original(root)  # signed source, parser, original helpers and both device binaries
    prev = root.parent/G_ARCHIVE
    old = g.checked(prev/'results/curated_e24.json',CONTROL)
    require(old['curation']==CURATION and old['root']==str(prev) and
            old['table_sha256']==sha256(prev/'results/curated_e24.csv'),'Wrong control curves')
    for seed,_ in STATIONS.values():
        name = f'G-{seed}'
        p = old['fits'][name]
        folder = prev/'runs'/name
        receipt = g.checked(folder/'fit.json',p['fit_sha256'])
        require(p['plan']['runner']==sha256(Path(g.__file__)) and
                p['initial']==sha256(folder/'epoch-0.loupf')==receipt['files']['epoch-0.loupf'] and
                p['final']==sha256(folder/'final.loupf')==receipt['final'] and
                p['log_sha256']==sha256(folder/'train.log'),'Changed archived G fit')
    return old


def release(root, audit_sha):
    cache = root.parent
    proof = g.checked(cache/'loup-f3r-scale-audit-v1/audit.json',audit_sha)
    require(proof['boundary_sha256']==sha256(cache/'loup-f3r-scale-boundary-v1/boundary.json') and
            proof['G_sha256']==CURATION,'Different admission boundary')
    manifest = g.checked(cache/RELEASE/'manifest.json',proof['manifest_sha256'])
    for arm,k in (('M3','3M'),('M5','5M')):
        tier = proof['tiers'][k]
        require(tier['new_formulas']==tier['new_parents']==0 and
                tier['added']==manifest['tiers'][k]['additions']==SIZE[arm]-SIZE['G'],f'Unapproved {k} cohort')
    return manifest,proof['manifest_sha256']


def verify_data(root,manifest,arm=None):
    cache = root.parent
    c = g.checked(cache/'loup-f3r-curated-v1/curation.json',CURATION)
    require(manifest['files']['matpes.xyz']['sha256']==c['variants']['G']['matpes']['sha256'],'Changed MatPES')
    check = {k:FILES[k] for k in inputs(arm or 'M5')}
    if arm is None:
        check['index.csv'] = SIZE['M5']-FILES['matpes.xyz']
        require(c['index']['sha256']==sha256(cache/'loup-f3r-curated-v1/index.csv'),'Wrong G index')
    for k,n in check.items():
        path = cache/RELEASE/k
        pin = manifest['files'][k]
        require(pin['frames']==n and path.stat().st_size==pin['bytes'] and sha256(path)==pin['sha256'],k)
    for path,digest in BASE['validation'].items():
        require(sha256(cache/path)==digest,'Changed internal validation')


def data_args(root,control_fit,arm):
    cmd = control_fit['command']
    valid = cmd[cmd.index('--valid-head'):cmd.index('--head-weight')]
    return [*(tok for name in inputs(arm) for tok in
              ('--train-head',('matpes' if name=='matpes.xyz' else 'omat24')+'='+str(root.parent/RELEASE/name))),*valid]


def recipe(root,old,arm,seed):
    # Use the signed zero-state reload recipe, NOT an S or L checkpoint.
    prior = old['fits'][f'S-{seed}']['command']
    anchor = root.parent/G_ARCHIVE/'runs'/f'G-{seed}'/'epoch-0.loupf'
    data = data_args(root,old['fits'][f'G-{seed}'],arm)
    trainer = root/f"src{old['fits'][f'G-{seed}']['plan']['sm']}"/g.angular.GATE/'bin/loup_f_train'
    require(trainer.samefile(prior[0]) and prior[prior.index('--load-ckpt')+1]==str(anchor) and
            data[data.index('--valid-head'):]==prior[prior.index('--valid-head'):prior.index('--load-ckpt')],
            'Changed signed G initialization or budget')
    return [str(trainer),*data,*prior[prior.index('--load-ckpt'):]]


def capacity(rows, draws, arm):
    """Host steady-state allocation census; distinguish from measured peak RSS."""
    cap=n=heap=csr=0
    for name in inputs(arm):
        r = rows[name]
        count = int(r['frames'])
        require(count==FILES[name],f'Wrong native frame count for {name}')
        # libstdc++ vector::insert; first block move, subsequent full blocks append.
        if cap<n+count:
            cap=n+max(n,count)
        n+=count
        heap+=int(r['heap_bytes'])
        csr+=int(r['csr_bytes'])
    frame_bytes, = {int(r['frame_bytes']) for r in rows.values()}
    require(n==SIZE[arm] and len(draws)==72,'Wrong capacity inputs')
    resident = heap+csr+cap*frame_bytes
    peak_n = max(int(r['max_batch_atoms']) for r in draws)
    peak_e = max(int(r['max_batch_edges']) for r in draws)
    # Geometric high-water buffers. 32 KiB/site bounds V42 FP32 primal/dual,
    # site tape and joint scratch. xyz + i,j,frame = 24 B/edge per list.
    scratch = 32768*(peak_n*3//2+64)+48*(peak_e*3//2+256)
    require(scratch < GIB,'Batch capacities outside signed V42 envelope')
    return dict(frame_capacity=cap,frame_bytes=frame_bytes,heap_bytes=heap,csr_bytes=csr,
                resident_bytes=resident,min_available_gib=math.ceil(1.15*resident/GIB)+24,
                max_batch_atoms=peak_n,max_batch_edges_per_list=peak_e,variable_device_bound_bytes=scratch)


def sampling(population):
    """Design moments, not model uncertainty. SRS without replacement within each epoch."""
    pool = {r['block']:r for r in population if r['block'] in ('ordinary','add3','add5')}
    n = sum(int(r['frames']) for r in pool.values())
    k = n-FILES['ordinary.xyz']
    p = 438439/n
    miss = (1-p)**24
    # P(neither observed)/P(one missed)^2, accumulated over 24 shuffles.
    cov = miss**2*math.expm1(24*math.log1p(-438439/((n-1)*(n-438439))))
    def moment(total,squares):
        var = 24*438439*(n-438439)/(n-1)*(squares/n-(total/n)**2)
        return dict(mean=total*p*24,sd=math.sqrt(var))
    result = dict(pool=n,visits_per_frame=24*p,unique_expected=n*(1-miss),
                  added_unique_expected=k*(1-miss),added_unique_sd=math.sqrt(k*miss*(1-miss)+k*(k-1)*cov),
                  added_presentations=moment(k,k))
    for field in ('rare','low'):
        result[field+'_ordinary_sites'] = moment(sum(int(r[field]) for r in pool.values()),
                                                sum(int(r[field+'2']) for r in pool.values()))
    return result


def verify_replay(root,out,arms):
    historical = read_csv(root.parent/G_ARCHIVE/'results/curated_e24.csv')
    ref = {(r['seed'],r['epoch']):r for r in historical if r['arm']=='G'}
    rows = read_csv(out/'scale_draw.csv')
    uptake = read_csv(out/'scale_uptake.csv')
    require(len(rows)==72*len(arms),'Incomplete replay')
    result = {}
    for arm in arms:
        selected = [r for r in rows if r['arm']==arm]
        require(len(selected)==len(ref)==72 and {(r['seed'],r['epoch']) for r in selected}==set(ref),'Wrong seeds')
        for r in selected:
            old = ref[r['seed'],r['epoch']]
            require(int(r['unique_trajectories'])==65536 and int(r['unique_parents'])<=1782743,'Coverage changed')
            if arm=='G':
                require(r['edges']==old['s1_edges']==old['s2_edges'] and
                        all(r[k]==old[k] for k in ('atoms','uid_fnv','draw')),'Wrong historical G replay')
            else:
                require(r['uid_fnv']!=old['uid_fnv'] and r['draw']!=old['draw'] and
                        (r['replay_overlap_G']=='65536')==(r['epoch']=='1'),'Unexpected sampler coupling')
        mass = [r for r in uptake if r['arm']==arm and r['epoch']=='0']
        require(sum(int(r['frames']) for r in mass)==SIZE[arm],'Missing population')
        result[arm] = sampling(mass)
    return result


def prepare(root,old,audit_sha):
    manifest,release_sha = release(root,audit_sha)
    verify_data(root,manifest)
    cmd = ['g++','-std=c++17','-O3','-pthread','-fopenmp','-D__host__=','-D__device__=','-D__forceinline__=inline',
           '-I'+str(root/'src86'/g.angular.GATE),str(DRAW.resolve()),'-o',str(root/'scale_draw')]
    require(not any((root/k).exists() for k in ('prepared.json','scale_draw.csv','scale_uptake.csv','capacity.csv')),
            'Need fresh preparation directory')
    subprocess.run(cmd,check=True)
    species = subprocess.check_output([root/'scale_draw',root.parent/'loup-f3r-curated-v1',root,
        ' '.join(map(str,covalent_radii[:90])),root.parent/RELEASE],text=True)
    require(all(list(map(int,species.split()))==old['fits'][f'G-{s}']['header']['species'] for s,_ in STATIONS.values()),
            'Not the signed G vocabulary')
    uncertainty = verify_replay(root,root,SIZE)
    census = {Path(r['path']).name:r for r in read_csv(root/'capacity.csv')}
    schedule = read_csv(root/'scale_draw.csv')
    limits = {arm:capacity(census,[r for r in schedule if r['arm']==arm],arm) for arm in ('M3','M5')}
    commands = {f'{a}-{s}':recipe(root,old,a,s) for s,order in STATIONS.values() for a in order}
    save(root/'frozen.json',{a:data_args(root,old['fits']['G-42'],a) for a in limits})
    packet = dict(control=CONTROL,curation=CURATION,release=release_sha,boundary=audit_sha,build=g.BUILD,
        frozen=sha256(root/'frozen.json'),commands=commands,station_order=STATIONS,runner=sha256(RUNNER),
        preflight=sha256(Path(__file__)),audit_source=sha256(DRAW),audit_binary=sha256(root/'scale_draw'),
        compile=cmd,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
        draw=sha256(root/'scale_draw.csv'),uptake=sha256(root/'scale_uptake.csv'),census=sha256(root/'capacity.csv'),
        sampling=uncertainty,capacity=limits)
    save(root/'prepared.json',packet)
    print('CAPACITY',limits,flush=True)
    print('PREPARED',sha256(root/'prepared.json'))


def approved(root,old,prepared_sha):
    packet = g.checked(root/'prepared.json',prepared_sha)
    manifest,release_sha = release(root,packet['boundary'])
    require(packet['control']==CONTROL and packet['curation']==CURATION and packet['release']==release_sha and
            packet['build']==g.BUILD and packet['commands']=={f'{a}-{s}':recipe(root,old,a,s)
            for s,order in STATIONS.values() for a in order},'Changed approved study')
    for key,path in [('runner',RUNNER),('preflight',Path(__file__)),('audit_source',DRAW),
                     ('audit_binary',root/'scale_draw'),('frozen',root/'frozen.json'),('draw',root/'scale_draw.csv'),
                     ('uptake',root/'scale_uptake.csv'),('census',root/'capacity.csv')]:
        require(packet[key]==sha256(path),f'Changed {key}')
    return packet,manifest
