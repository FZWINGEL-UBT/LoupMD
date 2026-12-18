# SPDX-License-Identifier: GPL-2.0-only
"""CPU proof for the separate X3 fixed-slot substitution. No primary writes."""

import csv
import math
from pathlib import Path
import subprocess

import scale_preflight as sp
from scale_preflight import STATIONS, g, read_csv, require, save, sha256

PRIMARY = '161426b2af3afeef79daa7125f70ee8d2dbf9ed05a177f413dcf428d8349807b'
DYNAMIC = 'f08a4fc4c426f8ff0cb837422af091ba2821b0985318fc45eabbfabdf8164fe2'
RELEASE = 'loup-f3r-x3-v1'
SCALE = 'loup-f3r-scale-e24'
FILES = {'matpes.xyz':315276,'ordinary.xyz':1474560,'add3_prefix.xyz':896868,
         'dynamic.xyz':83971,'protected.xyz':229325}
DRAW = Path(__file__).with_name('x3_draw.cpp')
RUNNER = DRAW.with_name('x3.py')
OUTPUTS = {'audit_binary':'x3_draw','frozen':'frozen.json','draw':'scale_draw.csv','uptake':'scale_uptake.csv',
           'census':'capacity.csv','witness':'substitutions.csv'}


def release(root,old,audit_sha):
    cache = root.parent
    base,static = sp.approved(cache/SCALE,old,PRIMARY)
    proof = g.checked(cache/'loup-f3r-x3-audit-v1/audit.json',audit_sha)
    manifest = g.checked(cache/RELEASE/'manifest.json',proof['manifest_sha256'])
    dyn = g.checked(cache/'loup-f3r-dynamics-native-v1/native.json',DYNAMIC)
    require(manifest['dynamic_native_sha256']==DYNAMIC and proof['dynamic_release_sha256']==dyn['release'] and
            proof['dynamic_audit_sha256']==sha256(cache/'loup-f3r-dynamics-audit-v1/audit.json') and
            proof['primary_manifest_sha256']==base['release'] and proof['primary_audit_sha256']==base['boundary'] and
            proof['G_sha256']==sp.CURATION and proof['added']==980839 and proof['substituted']==83971 and
            proof['start']==2371428 and proof['end_exclusive']==2455399 and proof['totals']['frames']==3000000 and
            proof['new_long120_formulas']==proof['lost_parents']==proof['lost_formulas']==0,'Different X3 intervention')
    require(all(manifest['files'][k]['sha256']==static['files'][k]['sha256']
                for k in ('matpes.xyz','ordinary.xyz','protected.xyz')) and
            manifest['files']['dynamic.xyz']['sha256']==dyn['files']['dynamic.xyz'],'Changed X3 blocks')
    return proof,manifest


def verify_data(root,manifest):
    cache = root.parent
    for k,n in FILES.items():
        path = cache/RELEASE/k
        pin = manifest['files'][k]
        require(pin['frames']==n and path.stat().st_size==pin['bytes'] and sha256(path)==pin['sha256'],k)
    for path,pin in sp.BASE['validation'].items():
        require(sha256(cache/path)==pin,'Changed validation')


def commands(root,old):
    data = [tok for name in FILES for tok in ('--train-head',('matpes' if name=='matpes.xyz' else 'omat24')+
            '='+str(root.parent/RELEASE/name))]
    result = {}
    for seed,_ in STATIONS.values():
        cmd = sp.recipe(root,old,'M3',seed)
        result[f'X3-{seed}'] = [cmd[0],*data,*cmd[cmd.index('--valid-head'):]]
    return result


def write(path,rows):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def reconcile(root,raw,proof):
    # The frozen audit counts only original protected dynamics as trajectories.
    # x3_draw.cpp verified a bijection of added UIDs to disjoint trajectories.
    draws = read_csv(raw/'scale_draw.csv')
    uptake = read_csv(raw/'scale_uptake.csv')
    original = [row for row in read_csv(root.parent/SCALE/'scale_draw.csv') if row['arm']!='M5']
    require([r for r in draws if r['arm']!='X3']==original and len(draws)==216,'Changed M3 or G exposure')
    mass = {(r['arm'],r['seed'],r['epoch'],r['block']):r for r in uptake}
    require(len(mass)==len(uptake),'Duplicate group')
    def group(arm,seed,ep,block):
        return mass[arm,str(seed),str(ep),block]
    for row in uptake:
        if row['block']=='dynamic_added':
            row['unique_trajectories']=row['unique_frames']
    new = [r for r in draws if r['arm']=='X3']
    base = [r for r in original if r['arm']=='M3']
    totals = {}
    for x,m,p in zip(new,base,read_csv(root/'substitutions.csv'),strict=True):
        seed,ep = int(x['seed']),int(x['epoch'])
        require(all(x[k]==m[k]==p[k] for k in ('draw','seed','epoch')) and x['uid_fnv']!=m['uid_fnv'] and
                all(x[k]==m[k] for k in ('replay_overlap_G','unique_frames')),'Wrong ordinal replay')
        a = group('X3',seed,ep,'dynamic_added')
        b = group('M3',seed,ep,'static_removed')
        require(a['frames']==b['frames']==p['replacements'] and a['unique_frames']==b['unique_frames'] and
                a['unique_frames']==a['unique_parents']==a['unique_trajectories'],'Wrong replacement dose')
        x['unique_trajectories'] = str(int(x['unique_trajectories'])+int(a['unique_trajectories']))
        for k in ('matpes','ordinary','add3_prefix','protected_static','protected_dynamics'):
            require(dict(group('M3',seed,ep,k),arm='X3')==group('X3',seed,ep,k),'Changed fixed block')
        total = totals.setdefault(seed,dict.fromkeys(('frames','atoms','edges','low','high','rare'),0))
        total['frames']+=int(a['frames'])
        for k in ('atoms','edges','low','high','rare'):
            total[k]+=int(a[k])-int(b[k])
        require(all(int(x[k])-int(m[k])==total[k] for k in ('atoms','edges')),'Nonlocal dose change')
        total['distinct']=int(a['unique_frames'])
    available = [r for r in uptake if r['arm']=='X3' and r['epoch']=='0']
    for key,k in [('frames','frames'),('atoms','atoms'),('low','low_sites'),('high','high_sites')]:
        require(sum(int(r[key]) for r in available)==proof['totals'][k],'Wrong available '+key)
    write(root/'scale_uptake.csv',uptake)
    write(root/'scale_draw.csv',draws)
    return totals,new


def allowance(root,draws):
    # Deliberately overcharge: keep the complete M3 graph census AND all
    # dynamic graphs even though the last 83,971 static graphs are removed.
    rows = read_csv(root/'capacity.csv')
    require(sum(int(r['frames']) for r in rows)==3083971,'Wrong graph census')
    heap,csr = (sum(int(r[k]) for r in rows) for k in ('heap_bytes','csr_bytes'))
    cap=n=0
    for count in FILES.values():
        if cap<n+count:
            cap=n+max(n,count)
        n+=count
    frame, = {int(r['frame_bytes']) for r in rows}
    resident = heap+csr+cap*frame
    peak_n = max(int(r['max_batch_atoms']) for r in draws)
    peak_e = max(int(r['max_batch_edges']) for r in draws)
    scratch = 32768*(peak_n*3//2+64)+48*(peak_e*3//2+256)
    require(scratch < sp.GIB,'Batch outside signed capacity envelope')
    return dict(frame_capacity=cap,frame_bytes=frame,heap_bytes=heap,csr_bytes=csr,resident_bytes=resident,
                min_available_gib=math.ceil(1.15*resident/sp.GIB)+24,max_batch_atoms=peak_n,
                max_batch_edges_per_list=peak_e,variable_device_bound_bytes=scratch)


def prepare(root,old,audit_sha):
    proof,manifest = release(root,old,audit_sha)
    verify_data(root,manifest)
    cache = root.parent
    original = cache/'loup-f3r-curated-v1'
    static = cache/sp.RELEASE
    addon = cache/'loup-f3r-dynamics-v1'
    curated = g.checked(original/'curation.json',sp.CURATION)
    m = g.checked(static/'manifest.json',proof['primary_manifest_sha256'])
    d = g.checked(addon/'release.json',proof['dynamic_release_sha256'])
    for path,pin in [(original/'index.csv',curated['index']), (static/'index.csv',m['files']['index.csv']),
                     (static/'add3.xyz',m['files']['add3.xyz']), (addon/'index.csv',d['files']['index.csv']),
                     (addon/'dynamic.xyz',d['files']['dynamic.xyz']), (cache/RELEASE/'index.csv',manifest['files']['index.csv'])]:
        require(sha256(path)==pin['sha256'],str(path))
    for head in sp.HEADS:
        require(sha256(original/'G'/f'{head}.xyz')==curated['variants']['G'][head]['sha256'],head)
    raw = root/'raw'
    raw.mkdir()
    require(not any((root/k).exists() for k in OUTPUTS.values()),'Need fresh output')
    subprocess.run(compile_command(root),check=True)
    species = subprocess.check_output([root/'x3_draw',original,static,addon,raw,
                                      ' '.join(map(str,sp.covalent_radii[:90]))],text=True)
    require(all(list(map(int,species.split()))==old['fits'][f'G-{s}']['header']['species'] for s,_ in STATIONS.values()),
            'Wrong G vocabulary')
    for f in ('capacity.csv','substitutions.csv'):
        (raw/f).rename(root/f)
    seal(root,old,audit_sha,proof)


def compile_command(root):
    return ['g++','-std=c++17','-O3','-pthread','-fopenmp','-D__host__=','-D__device__=','-D__forceinline__=inline',
            '-I'+str(root/'src86'/g.angular.GATE),str(DRAW.resolve()),'-o',str(root/'x3_draw')]


def seal(root,old,audit_sha,proof):
    totals,draws = reconcile(root,root/'raw',proof)
    limits = allowance(root,draws)
    recipes = commands(root,old)
    cmd42 = recipes['X3-42']
    save(root/'frozen.json',{'X3':cmd42[1:cmd42.index('--load-ckpt')]})
    packet = dict(control=sp.CONTROL,curation=sp.CURATION,release=proof['manifest_sha256'],boundary=audit_sha,
        build=g.BUILD,commands=recipes,runner=sha256(RUNNER),preflight=sha256(Path(__file__)),audit_source=sha256(DRAW),
        compile=compile_command(root),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
        primary=PRIMARY,dynamic=DYNAMIC,capacity={'X3':limits},dose=totals,**{k:sha256(root/v) for k,v in OUTPUTS.items()})
    save(root/'prepared.json',packet)
    print('CAPACITY',limits,'DOSE',totals,flush=True)
    print('PREPARED',sha256(root/'prepared.json'))


def approved(root,old,prepared_sha):
    packet = g.checked(root/'prepared.json',prepared_sha)
    proof,manifest = release(root,old,packet['boundary'])
    require(packet['primary']==PRIMARY and packet['dynamic']==DYNAMIC and packet['control']==sp.CONTROL and
            packet['curation']==sp.CURATION and packet['release']==proof['manifest_sha256'] and
            packet['build']==g.BUILD and packet['commands']==commands(root,old),'Wrong X3 study')
    pins = dict(runner=RUNNER,preflight=Path(__file__),audit_source=DRAW,**{k:root/v for k,v in OUTPUTS.items()})
    for k,path in pins.items():
        require(sha256(path)==packet[k],k)
    return packet,manifest
