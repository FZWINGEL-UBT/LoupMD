#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One read of released TRAIN XYZs and ledgers. No network, evaluation or fits.

Kaplan et al., MatPES PBE v2025.3 (arXiv:2503.04070); Barroso-Luque et al.,
OMat24 TRAIN 241018/251210 (arXiv:2410.12771). See docs/loup_f3r/INTEGRITY.md.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict, namedtuple
from itertools import combinations, islice
from multiprocessing import get_context
from pathlib import Path

import ase
import numpy as np
from ase.data import chemical_symbols, covalent_radii

from freeze import DOC, HEADS, PLAN, ROOT, SPEC, check_files, million, require, training_blocks
from joint_split import identity
from release_slice import PROTOTYPES
import benchmark_external as be

TRAIN = tuple(PLAN['training_order'])
N = PLAN['exposure']['available']
E24 = 'dc5ca8ef86e8518461e57d1ddd695b45193e8b37a09240d781ce352e986385a5'
Meta = namedtuple('Meta', 'block frame head origin origin_frame shard key uid parent reduced_formula '
                         'family temperature_K source stem trajectory step raw_mic_sha256 frame_sha256 byte_offset bytes')
FIELDS = ('sites volume_A3_per_atom reciprocal_max min_A min_ratio lattice_min_A nonH_sub_A '
          'energy_eV_per_atom max_abs_stress_eVA3 pressure_eVA3 peak_eVA force_rms_eVA net_eVA '
          'drift_eVA low_sites high_sites weight stress_deviator_eVA3').split()
SITES, VPA, RECIP, MIN, RATIO, LATTICE, HEAVY, E, S, P, F, RMS, NET, DRIFT, LOW, HIGH, WEIGHT, DEV = range(len(FIELDS))
QUANTILES = [0, .001, .01, .5, .9, .99, .999, 1]
CHUNK = 8192


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while raw := f.read(1 << 20):
            h.update(raw)
    return h.hexdigest()


def load_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class Native:
    def __init__(self, work):
        cpp = Path(__file__).with_suffix('.cpp')
        so = work/'integrity.so'
        self.flags = ['-std=c++17', '-O3', '-Wall', '-Wextra', '-fopenmp', '-fPIC', '-shared']
        subprocess.run(['g++', *self.flags, cpp, '-o', so], check=True, env=dict(os.environ, TMPDIR=str(work)))
        self.lib = ct.CDLL(str(so))
        strings = ct.POINTER(ct.c_char_p)
        self.lib.initialize.argtypes = [ct.c_int,ct.c_int]
        self.lib.scan.argtypes = [ct.c_int, ct.c_int, strings, strings, strings, ct.c_void_p, ct.c_void_p]
        self.lib.chemistry.argtypes = [ct.c_char_p, ct.c_int, ct.c_void_p]
        self.lib.compare.argtypes = [ct.c_char_p]
        self.lib.compare.restype = ct.c_longlong
        self.symbols = (ct.c_char_p * 90)(*(s.encode() for s in chemical_symbols[:90]))
        self.radii = np.ascontiguousarray(covalent_radii, dtype=np.float64)
        self.binary = digest(so)

    def scan(self, head, raws, forms):
        n = len(raws)
        array = ct.c_char_p * n
        values = np.empty((n, len(FIELDS)), dtype=np.float64)
        bad = self.lib.scan(n, HEADS.index(head), array(*raws), array(*(f.encode() for f in forms)),
                            self.symbols, self.radii.ctypes.data, values.ctypes.data)
        if bad != n:
            raise ValueError(f'Invalid geometry, composition or E/F/S at batch row {bad}: {forms[bad]}')
        require(np.isfinite(values).all(), 'non-finite derived quantities')
        return values


def provenance(cache):
    pins = PLAN['docs_sha256']
    purge = json.loads(million.load('holdout_purge.json', pins['holdout_purge.json']))
    growth = json.loads(million.load('growth.json', pins['growth.json']))
    require(growth['bp100_sha256'] == pins['holdout_purge.json'], 'wrong growth prefix')
    source = json.loads(million.load('million_sources.json', million.SOURCE_SHA256))
    omat = source['omat24']
    shards = {r['shard']: r for r in csv.DictReader(million.load(omat['member_index'], omat['index_sha256']).splitlines())}
    lock = 'loup-f2-data/independent/locked/lock.json'
    drop = PLAN['purge']+'/bp100/drop.csv'
    proto = PLAN['development']+'/prototypes.csv'
    extra = {PLAN['purge']+'/manifest.json': pins['holdout_purge.json'],
             PLAN['growth']+'/growth.json': pins['growth.json'], drop: purge['outputs']['bp100/drop.csv'],
             proto: PROTOTYPES, **PLAN['exclusion_only']}
    check_files(cache, extra)
    lock_meta = json.loads((cache/lock).read_text())
    history = lock_meta['history']
    radial = json.loads(million.load('radial_data_audit.json', history['radial_audit_sha256']))
    targeted = json.loads(million.load(radial['prefix_manifest'], radial['prefix_sha256']))
    diverse_path = 'loup-f2-data/diverse65/diverse_audit.json'
    extra[diverse_path] = history['diverse_audit_sha256']
    million.require_hash(cache/diverse_path, extra[diverse_path])
    diverse = json.loads((cache/diverse_path).read_text())['random']
    old = json.loads(million.load('../loup_f3r/e24_development.json', E24))['audit']
    ledgers = {name: v['csv'] for name, v in purge['inputs'].items() if name!='stratified'}
    ledgers['growth_random'] = dict(path=PLAN['growth']+'/random/omat24.csv', sha256=growth['random']['sha256']['omat24.csv'])
    for name in ledgers:
        if name=='growth_random':
            continue
        head, _, stage = name.partition('_')
        for suffix in ('xyz','csv'):
            if name=='random':
                pin = diverse['sha256']['omat24.'+suffix]
            else:
                prior = radial if stage=='radial' else targeted
                pin = prior[head][('prefix_' if stage=='million' else 'extra_')+suffix+'_sha256']
            require(pin==purge['inputs'][name][suffix]['sha256'], (name, suffix, 'prior TRAIN pin'))
    blocks = dict(zip(TRAIN, training_blocks(), strict=True))
    require(N==2019167 and TRAIN==('bp100','omat24_million','growth_random','omat24_targeted','omat24_radial','random'),
            'different freeze')
    xyz = {k: (HEADS[int(k!='bp100')], v['frames'], v['xyz']) for k,v in blocks.items()}
    for head in HEADS:
        name = f"{PLAN['development']}/{head}.xyz"
        xyz['dev_'+head] = head, (512 if head=='matpes' else 3072), dict(path=name,sha256=be.XYZ[head])
    for head,(name,sha) in zip(HEADS, PLAN['validation'].items(), strict=True):
        require(head in name, 'wrong validation order')
        xyz['valid_'+head] = head, 512, dict(path=name,sha256=sha)
    inputs = dict(extra)
    for pin in [*ledgers.values(), *(v[2] for v in xyz.values())]:
        inputs[pin['path']] = pin['sha256']
    frozen = dict(inputs=inputs, order=TRAIN, exposure=PLAN['exposure'], prior_E24=E24,
                  million_sources=million.SOURCE_SHA256, static_shards=omat['index_sha256'],
                  long120_blind=be.TABLES['long120_blind.csv'], radial=history['radial_audit_sha256'],
                  targeted=radial['prefix_sha256'], units={k:source[k]['stress'] for k in HEADS} | {'E_F':source['energy']})
    excluded = {Path(p).name:load_csv(cache/p) for p in PLAN['exclusion_only'] if p.endswith('.csv')}
    drops = {(r['block'],r['frame']):r for r in load_csv(cache/drop)}
    require(len(drops)==purge['plans']['bp100']['drop_frames'], 'drop count')
    stems = {r['uid']:r['prototype_stem'] for r in load_csv(cache/proto)}
    prior = dict(purge=purge['plans']['bp100'], growth=growth['random'], radial=radial['omat24'],
                 targeted=targeted, diverse=diverse, old=old, quarantine=set(lock_meta['quarantined_members']))
    return xyz, ledgers, shards, drops, stems, excluded, prior, frozen


def ledger_rows(cache, block, ledgers, drops, shards, old, dev_forms):
    origins = ('matpes_million','matpes_targeted') if block=='bp100' else (block,)
    for name in origins:
        pin = ledgers[name]
        h = hashlib.sha256()
        rows = hits = 0
        with (cache/pin['path']).open('rb', buffering=1<<20) as f:
            def lines():
                for raw in f:
                    h.update(raw)
                    yield raw.decode()
            reader = csv.reader(lines())
            header = next(reader)
            require(header[:13]=='frame shard key uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom reciprocal_max'.split(), name)
            mic = header.index('raw_mic_sha256')
            frame_hash = header.index('frame_sha256')
            for i,r in enumerate(reader):
                frame,shard,key,uid,parent,form,family,temp = r[:8]
                require(str(i)==frame and parent and form and uid and key.isdecimal(), (name,i))
                if (name,frame) in drops:
                    drop = drops.pop((name,frame))
                    require([drop[k] for k in ('uid','parent','reduced_formula','sites','frame_sha256')]==
                            [uid,parent,form,r[8],r[frame_hash]], 'drop identity')
                    continue
                traj = step = stem = ''
                if block=='bp100':
                    require(shard=='train.parquet', shard)
                    source = 'matpes/'+family
                else:
                    require(uid.startswith(parent+'_'), 'OMat sid parent')
                    stem = family.partition(':')[0]
                    if block=='random':
                        source = shard.split('/')[1]
                        traj,step = r[header.index('trajectory')],r[header.index('step')]
                        require(shard==f'train/{source}/train.aselmdb' and uid==traj+'_'+step and step.isdecimal(), uid)
                    else:
                        shard_info = shards[shard]
                        require(shard_info['split']=='train' and temp==shard_info['sampling_K'], shard)
                        source = 'rattled-'+temp
                hits += form in dev_forms
                rows += 1
                require(len(r[mic])==64, 'missing raw geometry signature')
                yield (name,i,sys.intern(shard),key,uid,parent,form,family,temp,sys.intern(source),stem,
                       traj,step,r[mic],r[frame_hash]), r[8:13], (r[13] or '1') if mic==14 else None
        require(h.hexdigest()==pin['sha256'], name)
        require(old['blocks'][name]==dict(rows=rows, development_formula_rows=hits, ledger=h.hexdigest()),
                (name, 'E24 metadata drift'))


def stream(cache, native, xyz, ledgers, shards, drops, stems, old):
    blind = be.table(DOC, 'long120_blind.csv')
    dev_forms = {r['reduced_formula'] for r in blind}
    meta = []
    values = np.empty((sum(row[1] for row in xyz.values()),len(FIELDS)))
    require(native.lib.initialize(len(FIELDS),len(values))==0, 'metric schema')
    spans = {}
    for block,(head,count,pin) in xyz.items():
        start = len(meta)
        stream_hash = hashlib.sha256()
        train = block in TRAIN
        panel = [r for r in blind if r['head']==head] if block.startswith('dev_') else None
        if train:
            rows = ledger_rows(cache,block,ledgers,drops,shards,old,dev_forms)
        with (cache/pin['path']).open('rb', buffering=1<<20) as f:
            offset = 0
            for first in range(0,count,CHUNK):
                raws, references, weights = [],[],[]
                for frame in range(first,min(first+CHUNK,count)):
                    n,h = f.readline(),f.readline()
                    raw = n+h+b''.join(islice(f,int(n)))
                    stream_hash.update(raw)
                    sha = hashlib.sha256(raw).hexdigest()
                    if train:
                        info, reference, weight = next(rows)
                        uid,parent = info[4:6]
                        if head=='matpes':
                            valid = (b' matpes_id='+uid.encode()+b' ' in h and b' mp_id='+parent.encode()+b' ' in h
                                     and b'functional=PBE split=train' in h)
                        else:
                            valid = h.partition(b' sid=')[2].split(maxsplit=1)[0].decode()==uid
                        require(valid and sha==info[-1] and int(n)==int(reference[0]), (block,frame,'identity or bytes'))
                        references.append(reference)
                        if weight is not None:
                            weights.append((frame-first,float(weight)))
                    else:
                        uid,parent,form = identity(raw)
                        shard = key = ''
                        if panel is not None:
                            row = panel[frame]
                            require((uid,parent,form,str(frame),str(int(n)))==tuple(row[k] for k in
                                    ('uid','parent','reduced_formula','frame','sites')), (block,frame))
                            shard,key = row['source_zero_based'].rsplit(':',1)
                        info = (block,frame,shard,key,uid,parent,form,'','',block,stems.get(uid,''),'','','',sha)
                    meta.append(Meta(block,frame,head,*info,offset,len(raw)))
                    offset+=len(raw)
                    raws.append(raw)
                data = native.scan(head,raws,[r.reduced_formula for r in meta[start+first:]])
                if train:
                    ref = np.asarray(references,float)
                    tol = np.array([0,1e-8,2e-8,1e-8,1e-8])
                    ok = np.abs(data[:,[SITES,F,MIN,VPA,RECIP]]-ref)<=tol
                    if not ok.all():
                        i,j = np.argwhere(~ok)[0]
                        raise ValueError((block,first+i,'body vs ledger',j,ref[i],data[i]))
                    require(all(data[i,WEIGHT]==w for i,w in weights), (block,'weight mismatch'))
                values[start+first:len(meta)] = data
            require(not f.read(1) and (not train or next(rows,None) is None), (block,'trailing rows'))
        require(stream_hash.hexdigest()==pin['sha256'], pin['path'])
        spans[block] = slice(start,len(meta))
        print('verified',block,count,offset,flush=True)
    require(not drops and spans[TRAIN[-1]].stop==N, 'incomplete purge or TRAIN')
    return meta,values,spans


def intersections(meta,spans,excluded,old):
    # One key at a time; don't retain 2M Python sets for every key together.
    fields = ('uid','parent','reduced_formula','raw_mic_sha256','frame_sha256','shard_key','trajectory','stem')
    names = list(spans)
    split = {'train':names[:6], 'development':names[6:8], 'validation':names[8:]}
    counts = {name:{} for name in names}
    cross = {a+'/'+b:{} for a,b in combinations(names,2)}
    hold = {k:{name:{} for name in excluded} for k in split}
    overlaps = {a+'/'+b:{} for a,b in combinations(split,2)}
    mult = {name:{} for name in split}
    protected = {r['prototype_stem'] for r in excluded['records.csv'] if r['tier']!='seen'}
    certified = {tuple(sorted(map(int,re.findall('[0-9]+',r['reduced_formula'])))) for r in excluded['certified.csv']}
    require(not any(r.stem in protected for r in islice(meta,N) if r.stem), 'protected stem leakage')
    require(not any(tuple(sorted(map(int,re.findall('[0-9]+',r.reduced_formula)))) in certified
                    for r in islice(meta,spans['bp100'].stop)), 'certified shape leakage')
    for key in fields:
        def get(r):
            if key=='shard_key':
                return (r.head,r.shard,r.key) if r.shard else None
            return getattr(r,key)
        sets = {}
        for name,s in spans.items():
            c = Counter(x for i in range(s.start,s.stop) if (x:=get(meta[i])))
            counts[name][key] = dict(available=c.total(), distinct=len(c), max=max(c.values(),default=0))
            sets[name]=set(c)
        for a,b in combinations(names,2):
            cross[a+'/'+b][key] = len(sets[a]&sets[b])
        combined = {k:set().union(*(sets[name] for name in group)) for k,group in split.items()}
        for k,all_keys in combined.items():
            mult[k][key] = len(all_keys)
            for name,records in excluded.items():
                field = 'prototype_stem' if key=='stem' else key
                if key=='shard_key':
                    keys = {('omat24',r['member'],r['key']) for r in records if r.get('member') and r.get('key')}
                else:
                    keys = {r[field] for r in records if r.get(field)}
                    if key=='stem' and name=='pool.csv':
                        keys.update(r['family'].partition(':')[0] for r in records if r.get('family'))
                hold[k][name][key] = len(all_keys&keys) if keys and all_keys else None
        for a,b in combinations(split,2):
            overlaps[a+'/'+b][key]=len(combined[a]&combined[b]) if combined[a] and combined[b] else None
        if key in ('uid','parent','shard_key'):
            require(not overlaps['train/development'][key] and not overlaps['train/validation'][key], 'panel identity leak')
        if key in fields[:4]:
            for name in excluded:
                require((hold['train'][name][key] or 0)==old['overlaps'][name][key], (key,name,'prior exclusion'))
                require(not hold['development'][name][key], ('DEV',key,name))
            require((overlaps['train/development'][key] or 0)==old['overlaps']['development'][key], key)
        del sets,combined,c
    return dict(blocks=counts, distinct=mult, pairwise=cross, split=overlaps, exclusion_only=hold,
                excluded_shapes=len(certified),excluded_stems=len(protected))


def quantiles(x):
    return np.quantile(x,QUANTILES).tolist()


def metrics(data):
    n = data[:,SITES]
    result = dict(frames=len(n),atoms=int(n.sum()),low_sites=int(data[:,LOW].sum()),high_sites=int(data[:,HIGH].sum()))
    result['quantiles'] = {FIELDS[j]:quantiles(data[:,j]) for j in (SITES,VPA,MIN,RATIO,LATTICE,E,S,P,DEV,F,RMS,NET,DRIFT,WEIGHT)}
    total = np.sum(n*data[:,RMS]**2)
    drift = np.sum(n*data[:,DRIFT]**2)/3
    result.update(component_drift_floor_meV_A=1000*np.sqrt(drift/n.sum()),
                  drift_fraction_F2=drift/total if total else None, force_component_rms_eVA=np.sqrt(total/n.sum()),
                  nonH_sub_A=int(data[:,HEAVY].sum()), downweighted=int((data[:,WEIGHT]<1).sum()),
                  weight_above_one=int((data[:,WEIGHT]>1).sum()))
    return result


def flags(data):
    return {'drift_gt_1meV':data[:,DRIFT]>.001,'drift_gt_10meV':data[:,DRIFT]>.01,
            'net_gt_0p1':data[:,NET]>.1,'peak_gt_35':data[:,F]>35,'peak_gt_50':data[:,F]>50,
            'stress_gt_0p5':data[:,S]>.5,'stress_gt_1':data[:,S]>1,'stress_gt_2':data[:,S]>2,
            'positive_energy':data[:,E]>0, 'abs_energy_gt_30':np.abs(data[:,E])>30,
            'ratio_lt_0p6':data[:,RATIO]<.6, 'min_lt_1':data[:,MIN]<1,'self_lt_1':data[:,LATTICE]<1}


def energy_outliers(energy,parents):
    # Only the TRAIN head/parent/formula groups with >=5 observations qualify.
    # No model, element offset or other-head energy reference enters the score.
    order = np.lexsort((energy,parents))
    counts = np.bincount(parents)
    start = counts.cumsum()-counts
    def middle(x,idx):
        return .5*(x[idx[start+(counts-1)//2]]+x[idx[start+counts//2]])
    center = middle(energy,order)
    delta = np.abs(energy-center[parents])
    mad = middle(delta,np.lexsort((delta,parents)))
    eligible = counts[parents]>=5
    return eligible,eligible & (delta>np.maximum(.5,8*1.4826*mad[parents]))


def describe(meta,data,spans,prior,out):
    masks = flags(data)
    groups = {}
    parent_formula = np.fromiter((groups.setdefault((r.head,r.parent,r.reduced_formula),len(groups))
                                  for r in islice(meta,N)),dtype=np.int32,count=N)
    group_count = len(groups)
    del groups
    eligible,outliers = energy_outliers(data[:N,E],parent_formula)
    masks['parent_energy_outlier'] = np.pad(outliers,(0,len(data)-N))
    # Repeat the published TRAIN-only rare-earth stratification, extending it
    # to the growth arm. This is a chemistry covariate, not SCF certification.
    target = re.compile('Ce|Eu|Gd')
    masks['Ce_Eu_Gd'] = np.fromiter((bool(target.search(r.reduced_formula)) for r in meta),bool,count=len(meta))
    masks['Ce_Eu_Gd_stress_gt_1'] = masks['Ce_Eu_Gd'] & masks['stress_gt_1']
    names = list(masks)
    bits = np.zeros(len(data),dtype=np.uint32)
    for i,mask in enumerate(masks.values()):
        bits[mask] |= 1<<i
    sources = defaultdict(list)
    for i,r in enumerate(islice(meta,N)):
        sources[r.source].append(i)
    def summarize(indices):
        return metrics(data[indices]) | {'flags':{key:int(m[indices].sum()) for key,m in masks.items()}}
    groups = {name:summarize(s) for name,s in spans.items()}
    groups['omat24'] = summarize(slice(spans['bp100'].stop,N))
    groups['all_TRAIN'] = summarize(slice(N))
    by_source = {source:summarize(np.asarray(ix)) for source,ix in sources.items()}
    concentration = {}
    for block in TRAIN:
        s = spans[block]
        x = data[s]
        mask = masks['Ce_Eu_Gd'][s]
        stress2 = 3*x[:,P]**2+x[:,DEV]**2
        concentration[block] = dict(frames=int(mask.sum()), stress_gt_0p5=int((mask & (x[:,S]>.5)).sum()),
                                    stress_gt_1=int((mask & (x[:,S]>1)).sum()),
                                    stress_sq_share=stress2[mask].sum()/stress2.sum(),
                                    hydrostatic_sq_share=3*np.sum(x[:,P]**2)/stress2.sum())
    examples = {}
    for block in TRAIN:
        s = spans[block]
        x = data[s]
        examples[block] = {FIELDS[j]:int(np.abs(x[:,j]).argmax()) for j in (E,F,S,NET,DRIFT)}
        examples[block][FIELDS[RATIO]] = int(x[:,RATIO].argmin())
    for block,atoms in [('bp100',prior['purge']['retained_atoms']),('growth_random',prior['growth']['atoms']),
                        ('omat24_radial',prior['radial']['extra_atoms']),('random',prior['diverse']['atoms']),
                        ('omat24_targeted',prior['targeted']['omat24']['extra_atoms'])]:
        require(groups[block]['atoms']==atoms, (block,'prior atom count'))
    for cutoff,number in prior['growth']['peak_at_least_eV_A'].items():
        require(int((data[spans['growth_random'],F]>=int(cutoff)).sum())==number,'growth peak drift')
    require(groups['omat24_targeted']['nonH_sub_A']==prior['targeted']['omat24']['extra']['nonH_subangstrom_frames'],
            'targeted contact mismatch')
    with (out/'frames.csv').open('x',newline='',buffering=1<<20) as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow([*Meta._fields,*FIELDS,'flags'])
        for i,r in enumerate(islice(meta,N)):
            w.writerow((*r,*data[i].tolist(),int(bits[i])))
    return dict(quantile_probabilities=QUANTILES, blocks=groups, sources=by_source,
                flag_bits={k:1<<i for i,k in enumerate(names)},parent_formula_groups=group_count,
                energy_outlier_eligible=int(eligible.sum()),Ce_Eu_Gd=concentration,extreme_local_frames=examples)


def links(native,work,out,meta):
    pairs = work/'pairs.csv'
    candidates = native.lib.compare(os.fsencode(pairs))
    require(candidates>=0,'cannot write pairs')
    counters = defaultdict(Counter)
    values = defaultdict(list)
    with pairs.open(newline='') as f,(out/'links.csv').open('x',newline='') as target:
        rows = csv.DictReader(f)
        extra = ['block_a','frame_a','block_b','frame_b','same_parent','same_head','class','residual']
        w = csv.DictWriter(target,fieldnames=extra+rows.fieldnames,lineterminator='\n')
        w.writeheader()
        for r in rows:
            a,b = meta[int(r['i'])],meta[int(r['j'])]
            same = a.head==b.head
            kind = 'exact' if int(r['exact_mappings']) else 'near' if int(r['mappings']) else 'signature_only'
            group = ('train' if a.block in TRAIN and b.block in TRAIN else 'panel')+'/'+(
                      a.head if same else 'cross_head')
            c = counters[group]
            c[kind]+=1
            c['signature']+=int(r['signature'])
            c['ordered']+=int(r['ordered'])
            c['same_parent']+=a.parent==b.parent
            c['conflict']+=int(r['conflict'] or 0)
            residual = ''
            if kind!='signature_only':
                dE,dF,dS,fw,sw = (float(r[k]) for k in ('dE','dF','dS','force_work','stress_work'))
                if same:
                    residual = dE-fw-sw
                values[group+'/'+kind].append((abs(dE),dF,dS,abs(dE-fw-sw),abs(dE-fw+sw),abs(dE-fw),abs(sw)))
            w.writerow(dict(zip(extra,[a.block,a.frame,b.block,b.frame,int(a.parent==b.parent),int(same),kind,residual]))|r)
    distributions = {}
    for group,rows in values.items():
        data = np.asarray(rows)
        keys = ['abs_dE','dF','dS','abs_residual','abs_reverse_stress_residual','abs_no_stress_residual','abs_stress_work']
        if 'cross_head' in group:
            keys = keys[:3]
        distributions[group] = {k:quantiles(data[:,i]) for i,k in enumerate(keys)}
    return dict(candidates=candidates,counts=counters,quantiles=distributions)


def audit(cache,out,native,work):
    xyz,ledgers,shards,drops,stems,excluded,prior,frozen = provenance(cache)
    meta,data,spans = stream(cache,native,xyz,ledgers,shards,drops,stems,prior['old'])
    require(not any(r.shard in prior['quarantine'] for r in islice(meta,N)), 'quarantined member')
    relationships = intersections(meta,spans,excluded,prior['old'])
    require(relationships['blocks']['random']['trajectory']['distinct']==prior['diverse']['unique_trajectories'] and
            relationships['blocks']['growth_random']['reduced_formula']['distinct']==prior['growth']['formulas'] and
            relationships['blocks']['growth_random']['parent']['distinct']==prior['growth']['unique_parents'] and
            relationships['blocks']['bp100']['parent']['distinct']==prior['purge']['retained_parents'], 'prior parent support')
    ids = {}
    parents = np.fromiter((ids.setdefault(r.parent,len(ids)) for r in islice(meta,N)),dtype=np.int32,count=N)
    require(native.lib.chemistry(os.fsencode(out/'support.csv'),N,parents.ctypes.data)==0,'support write')
    del ids,parents
    analysis = describe(meta,data,spans,prior,out)
    geometry = links(native,work,out,meta)
    artifacts = {name:digest(out/name) for name in ('frames.csv','support.csv','links.csv')}
    code = [Path(__file__),Path(__file__).with_suffix('.cpp'),Path(__file__).with_name('freeze.py'),
            Path(__file__).with_name('joint_split.py'),Path(__file__).with_name('release_slice.py'),
            Path(million.__file__),Path(be.__file__),SPEC]
    return dict(protocol='F3R-integrity-1',backend='CPU FP64',host=platform.node(),python=platform.python_version(),
                numpy=np.__version__,ase=ase.__version__,threads=int(os.environ['OMP_NUM_THREADS']),
                compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),flags=native.flags,
                binary=native.binary,code={str(p.relative_to(ROOT)):digest(p) for p in code},
                frozen=frozen,relationships=relationships,labels=analysis,geometry=geometry,sha256=artifacts)


def in_workspace(job,*args,base=None):
    # NFS cannot remove the build directory while libgomp still maps its .so.
    # Exit the loader process before unlinking, including on an exception.
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        worker = get_context('spawn').Process(target=job,args=(Path(tmp),*args))
        worker.start()
        worker.join()
        require(worker.exitcode==0, f'{job.__name__} failed: {worker.exitcode}')


def publish(work,cache,out):
    release = work/'release'
    release.mkdir()
    result = audit(cache,release,Native(work),work)
    receipt = release/'integrity.json'
    receipt.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    receipt_hash = digest(receipt)
    (release/'integrity.sha256').write_text(receipt_hash+'  integrity.json\n')
    release.rename(out)
    print(out,receipt_hash)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    cache = args.cache.resolve(strict=True)
    out = args.out.resolve()
    require(cache==Path('/mnt/homes/zwingel') and out.is_relative_to(cache/'loup-f3r-integrity') and not out.exists(),
            'need shared cache and fresh integrity output')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=int(os.environ['OMP_NUM_THREADS'])<=6 and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1', 'CPU-only; limit OpenMP and BLAS threads')
    out.parent.mkdir(parents=True,exist_ok=True)
    in_workspace(publish,cache,out,base=out.parent)


if __name__=='__main__':
    main()
