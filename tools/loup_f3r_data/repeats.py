#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Metadata-only scale envelope for previously trained OMat24 static parents.

Barroso-Luque et al., arXiv:2410.12771 (CC BY 4.0). No XYZ, upstream data,
LMDB, trajectories, model or output keys. The full sources.py result remains
binding. Neither the sidecars nor any intermediate totals authorize reuse.
"""
import argparse
from io import BytesIO
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from freeze import PLAN, million, require
import acquire
from sources import GROWTH_OLD, STATIC, ledger, pinned
from prepare_growth import CensusReader, MEMBERS

CURATED = 'f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6'
SOURCES = 'd3c67cf781ac0ab0f9f5febd219d1f4a711d4e26c1c1bcb597bbac537bce06b1'
BOUNDARY = '8956d04f95c3b7e880981735a83cf96cd84bdd5e49566f4a86d5dac617ad582e'
CENSUS = 'c9d13f6cf36f1398f1c06f1b6c208f9217c75ab9578dc31b53de78f18d5ccd5d'


def sidecar(path,sha):
    with pinned(path,sha).open('rb') as f:
        return CensusReader(f).load()


def train(root,g,purge,members):
    # Bind the actual ordered UID,parent stream to G, not to an alternate
    # growth, pre-purge or trial arm. Only static parents authorize repeats.
    growth = json.loads(million.load('growth.json',PLAN['docs_sha256']['growth.json']))
    pins = {k:v['csv'] for k,v in purge['inputs'].items()}
    pins['growth_random'] = dict(path=PLAN['growth']+'/random/omat24.csv',sha256=growth['random']['sha256']['omat24.csv'])
    identity = hashlib.sha256()
    uids,keys,parents,sizes = set(),defaultdict(dict),{},{}
    dynamic = acquire.Boundary()
    unresolved = set()
    rows = 0
    for name in g['order'][1:]:
        path = pins[name]
        for r in ledger(root/path['path'],path['sha256']):
            uid,parent = r['uid'],r['parent']
            identity.update(f'{uid},{parent}\n'.encode())
            rows+=1
            if name=='random':
                dynamic.ingest(r)
                continue
            shard,key = r['shard'],int(r['key'])
            require(shard in members and uid.startswith(parent+'_') and key not in keys[shard],'static identity')
            pid = int(parent[3:])
            keys[shard][key]=pid
            uids.add(uid)
            formula,stem,n = r['reduced_formula'],r['family'].partition(':')[0],int(r['sites'])
            match = acquire.TAG.match(uid)
            if not stem or history.stem_shape(stem)!=history.shape(formula):
                unresolved.add(history.shape(formula))
            value = (formula,sys.intern(stem),sys.intern(match[1] if match else ''),n)
            if parents.setdefault(pid,value)!=value:
                parents[pid]=None
            if sizes.setdefault(formula,n)!=n:
                sizes[formula]=None
    require(rows==g['variants']['G']['omat24']['frames'] and identity.hexdigest()==g['trace']['omat24']['uid_parent'],
            'different G membership or order')
    require(len(uids)==sum(map(len,keys.values()))==1638349,'unexpected static row count')
    return parents,keys,sizes,uids,dynamic,unresolved


def vetoes(root,tmp,purge,uids,dynamic):
    # Distinguish reservations and queried arms from TRAIN-only history. The
    # historical holds here are the original 16 panel identity lists, not
    # the smaller "denied" set that the upstream generator subtracted.
    groups = {k:acquire.Boundary() for k in ('reserved','panels','queried','prepurge_MP','other_arms','prior_pools')}
    for name,pin in acquire.PAST.items():
        key = 'queried' if name.startswith('loup-f-refine/') and 'reserve/' not in name else 'reserved'
        for row in ledger(root/name,pin):
            groups[key].ingest(row)
    panel = groups['panels']
    stems = {}
    for name,pin in history.PROTOTYPES.items():
        for r in ledger(root/f'loup-f-{name}/panel/prototypes.csv',pin):
            if r['prototype_stem']:
                stems[r['uid']]=r['prototype_stem']
                panel.stems.add(r['prototype_stem'])
    _,hold,_,_ = sidecar(tmp/'boundary.pkl',BOUNDARY)
    require(set(hold)=={(k,h) for k in boundary.evals for h in boundary.heads},'panel inventory')
    for rows in hold.values():
        for uid,parent,form,_ in rows:
            panel.block(parent,form,stems.get(uid,''),uid)
    # sources.protect_history also protects every anonymous reserve shape,
    # including annotated rows, via phonondb_pairs.boundary.
    for name in acquire.thermal.growth.PINS:
        if name.endswith('.csv'):
            for row in ledger(root/name,acquire.thermal.growth.PINS[name]):
                groups['reserved'].shapes.add(history.shape(row['reduced_formula']))
    for name in ('matpes_million','matpes_targeted','stratified'):
        pin = purge['inputs'][name]['csv']
        group = groups['other_arms' if name=='stratified' else 'prepurge_MP']
        for row in ledger(root/pin['path'],pin['sha256']):
            group.ingest(row)
    for folder,pin in ((PLAN['growth'],PLAN['docs_sha256']['growth.json']),('loup-f2-data/growth-release',GROWTH_OLD)):
        base = root/folder
        release = json.loads(pinned(base/'growth.json',pin).read_text())
        for arm in ('random','novel'):
            if folder==PLAN['growth'] and arm=='random':
                continue
            for row in ledger(base/arm/'omat24.csv',release[arm]['sha256']['omat24.csv']):
                if row['uid'] not in uids:
                    groups['other_arms'].ingest(row)
    for name,(_,pin,_) in acquire.POOLS.items():
        for row in ledger(root/f'loup-f2-data/{name}/pool.csv',pin):
            groups['prior_pools'].ingest(row)
    groups['trajectory_train']=dynamic
    return groups


def count_keys(tmp,members,receipt,parents,keys,sizes):
    by_temp = defaultdict(Counter)
    remaining = defaultdict(Counter)
    sidecars = hashlib.sha256()
    for name,meta in sorted(members.items()):
        require(meta['split']=='train' and meta['calc_id'] in STATIC and '/241018/omat/train/' in meta['url']
                and receipt['inputs_sha256']['loup-f-balance/data/raw/'+name]==meta['sha256'],'source mismatch')
        raw = (tmp/(name+'.pkl')).read_bytes()
        sidecars.update(f'{name} {hashlib.sha256(raw).hexdigest()}\n'.encode())
        pin,data = CensusReader(BytesIO(raw)).load()
        require(pin==meta['sha256'],'wrong census shard')
        totals = by_temp[str(meta['sampling_K'])]
        totals['raw']+=meta['rows']
        selected = keys[name]
        seen = set()
        for (pid,z),rows in data.items():
            totals['prefiltered']+=len(rows)
            if pid not in parents:
                continue
            totals['same_parent_indexed']+=len(rows)
            value = parents[pid]
            for key,peak in rows:
                require(key not in seen,'duplicate key')
                seen.add(key)
                if key in selected:
                    require(selected[key]==pid,'G parent mismatch')
                    totals['already_G']+=1
                    continue
                if peak>50:
                    totals['peak_gt50']+=1
                    continue
                if not value or not value[2] or value[3]!=len(z) or sizes[value[0]]!=len(z) or boundary.formula(z)!=value[0]:
                    totals['ambiguous_composition_size_or_lineage']+=1
                    continue
                totals['same_parent_ceiling']+=1
                totals['peak_ge5']+=peak>=5
                totals['peak_ge35']+=peak>=35
                remaining[pid][meta['sampling_K']]+=1
        require(selected.keys()<=seen,'G keys absent from census')
    expected = json.loads(pinned(tmp.parent/'census.json',CENSUS).read_text())
    for k,v in by_temp.items():
        require(all(v[name]==expected[k][name] for name in ('raw','prefiltered')),'wrong census totals')
    return by_temp,remaining,sidecars.hexdigest()


def waterfall(remaining,groups,parents,unresolved):
    first,overlap = defaultdict(Counter),defaultdict(Counter)
    per_source = defaultdict(Counter)
    for pid,counts in remaining.items():
        parent = f'agm{pid:09d}'
        form,stem,tag,_ = parents[pid]
        shape = history.shape(form)
        failures = []
        for key,v in groups.items():
            for axis,blocked in (('parent',parent in v.parents),('formula',form in v.forms),
                                 ('stem_tag',stem in v.stems or tag in v.tags),('shape',shape in v.shapes)):
                if blocked:
                    failures.append(key+'/'+axis)
        if shape in unresolved or not stem or history.stem_shape(stem)!=shape:
            failures.append('active_unresolved_shape')
        reason = failures[0] if failures else 'unresolved_after_metadata'
        n = sum(counts.values())
        first[reason].update(keys=n,parents=1)
        per_source[reason].update(counts)
        for key in failures:
            overlap[key].update(keys=n,parents=1)
    return dict(precedence=list(groups),first=first,overlapping=overlap,by_temperature=per_source)


def main():
    global boundary,history
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    a = parser.parse_args()
    root = Path('/mnt/homes/zwingel')
    out = a.out.resolve()
    require(out.parent==root/'loup-f3r-integrity' and not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
            and os.environ['OPENBLAS_NUM_THREADS']==os.environ['OMP_NUM_THREADS']=='1','fresh output; CPU-only')
    path = root/'loup-f-million/data'
    os.environ.update(LOUPF_DATA_ROOT=str(root),LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    os.chdir(path)
    members = json.loads(pinned(path/'members.json',MEMBERS).read_text())
    sys.path.insert(0,str(million.RECIPE))
    import boundary
    import holdout_history as history
    acquire.history=history
    g = json.loads(pinned(root/'loup-f3r-curated-v1/curation.json',CURATED).read_text())
    receipt = json.loads(pinned(root/'loup-f3r-sources-data-v1/receipt.json',SOURCES).read_text())
    purge = json.loads(million.load('holdout_purge.json',PLAN['docs_sha256']['holdout_purge.json']))
    pinned(Path(acquire.__file__).with_name('sources.py'),receipt['script_sha256'])
    parents,keys,sizes,uids,dynamic,unresolved = train(root,g,purge,members)
    by_temp,remaining,sidecars = count_keys(path/'tmp',members,receipt,parents,keys,sizes)
    del keys,sizes
    counts = sum(by_temp.values(),Counter())
    print('Same-parent sidecar ceiling:',counts,len(remaining),flush=True)
    groups = vetoes(root,path/'tmp',purge,uids,dynamic)
    table = waterfall(remaining,groups,parents,unresolved)
    require(sum(v['keys'] for v in table['first'].values())==counts['same_parent_ceiling'],'incomplete accounting')
    current = g['index']['frames']
    known = receipt['eligible']['augmentation']
    require(known['frames']==sum(r['frames'] for k,r in receipt['by_relation_source_sites'].items()
                                  if k.startswith('augmentation/same_parent/') and k.endswith('/2-64')),'other relation')
    report = dict(scope='G static-parent TRAIN 241018, 2–64 sites; sidecar ceilings, NOT accepted keys or held clearance.',
                  coverage='Only the separate sources receipt applies the full history, probes, raw, UID and geometry checks.',
                  script_sha256=boundary.sha(Path(__file__)),pins=dict(G=CURATED,sources=SOURCES,members=MEMBERS,
                  sidecars=sidecars,boundary=BOUNDARY,census=CENSUS),shards=len(members),G_static_parents=len(parents),
                  current=current,needed_for_3M=3000000-current,totals=counts,by_temperature=by_temp,
                  parents_with_ceiling_keys=len(remaining),keys_at_parent_cap={k:sum(min(k,sum(v.values()))
                  for v in remaining.values()) for k in (1,2,3,4,5,8,10)},metadata=table,
                  all_history_raw_candidates=known,minimum_shortfall=3000000-current-known['frames'])
    with out.open('x') as f:
        f.write(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(boundary.sha(out),flush=True)


if __name__=='__main__':
    main()
