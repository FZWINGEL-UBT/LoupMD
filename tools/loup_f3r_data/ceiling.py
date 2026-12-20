#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One fixed, nested T fitting experiment. No historical models or DEV data.

OMat24 TRAIN only, Barroso-Luque et al. https://arxiv.org/abs/2410.12771
(CC BY 4.0). Freeze TRAIN ordinals before extracting their signed bytes.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from rotate_gap import M5, END, FILES, release
from scale_base import HOME, RELEASE, FIELDS, ADD3, ADD5, MP, ORDINARY, PROTECTED, digest, pinned, require, save

ROOT = HOME/'loup-f3r-ceiling-v1'
FREEZE = HOME/'loup-f3r-ceiling-freeze-v1'
ROTATION = 'c9cb18d9e7092918bcd02e61b12bb973bd17ed2988307c2e79558701926228cf'
AUDIT = 'e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a'
PROBE = '1b3f5125f401ce9b64f9588b698120aa54162d901fd1b0b9b172c060555354a3'
SEED = b'F3R-T-ceiling-v1\0'
TIERS = 256, 2048, 16384
EVAL = 2048
MIN_FORMULAS = 1000
SOURCES = {f'rattled-{k}-subsampled':str(k) for k in (300,500,1000)}
ELEMENT = re.compile(r'[A-Z][a-z]?')
TAG = re.compile(r'agm\d{9}_([A-Z0-9]+_\d+_spg\d+)_')


def rank(domain, text):
    return hashlib.sha256(SEED + domain.encode() + b'\0' + text.encode()).digest()


def provenance():
    files = release()
    primary = json.loads(pinned(RELEASE/'manifest.json',M5).read_text())
    guard = json.loads(pinned(HOME/'loup-f3r-scale-audit-v1/audit.json',AUDIT).read_text())
    audit = json.loads(pinned(HOME/'loup-f3r-rotate-audit-v1/audit.json',ROTATION).read_text())
    require(audit['manifest_sha256']==guard['manifest_sha256']==M5 and audit['primary_audit_sha256']==AUDIT
            and guard['index_sha256']==files['index.csv']['sha256'] and audit['eligible']['T']==4137311
            and audit['masked_additions']==318088 and audit['triplets']==1073202, 'T eligibility')
    require(all(primary[k]==guard[k] for k in ('boundary_sha256','overlay_sha256')), 'scale veto alignment')
    return dict(release_sha256=M5,index_sha256=files['index.csv']['sha256'],primary_audit_sha256=AUDIT,
                rotation_audit_sha256=ROTATION,probe_sha256=PROBE,boundary_sha256=primary['boundary_sha256'],
                overlay_sha256=primary['overlay_sha256'])


class Nominee(NamedTuple):
    priority: bytes
    ordinal: int
    stem: str
    tag: str
    temperature: str
    sites: int
    peak: float
    unit: bool


def nominate(pins):
    # The independent rotation proof covers exactly this fixed M5 byte order.
    # Reconstruct the narrower one-anchor, two-addition, no-tail population.
    probe = HOME/'loup-f3r-rotate-gap-v1/families.csv'
    with pinned(probe,PROBE).open(newline='') as f:
        excluded = {r['parent'].encode() for r in csv.DictReader(f)}
    require(len(excluded)==1536, 'historical TRAIN probe')
    old, additions, protected = Counter(), Counter(), set()
    index = RELEASE/'index.csv'
    h = hashlib.sha256()
    with index.open('rb') as f:
        header = next(f)
        require(header.decode().strip().split(',')==FIELDS, 'source schema')
        h.update(header)
        for n,bucket in ((ORDINARY,old),(ADD3+ADD5,additions),(PROTECTED,protected)):
            for _ in range(n):
                row = next(f)
                h.update(row)
                parent = row.split(b',',5)[4]
                if bucket is protected:
                    protected.add(parent)
                else:
                    bucket[parent] += 1
        require(not f.read(1) and h.hexdigest()==pins['index_sha256'], 'unsigned M5 ledger')
    allowed = {p for p,n in additions.items() if n==2 and old[p]==1 and p not in protected}
    require(len(allowed)==1070675 and len(allowed & excluded)==512, 'triplet population changed')
    del old, additions, protected
    print('Signed T triplet parents',len(allowed),flush=True)
    veto, by_formula = set(), {}
    count = 0
    with index.open('rb') as f:
        next(f)
        for ordinal,row in enumerate(islice(f,ORDINARY,END),ORDINARY):
            parent = row.split(b',',5)[4]
            if parent not in allowed and parent not in excluded:
                continue
            a = row.decode().rstrip('\n').split(',')
            if parent in excluded:
                veto.add(a[5])
                continue
            count += 1
            # Min hash of UID chooses one addition from the union of *triplet*
            # parents at this formula. All have exactly two equally ranked rows.
            priority = rank('nominate',a[3])
            if a[5] in by_formula and by_formula[a[5]].priority <= priority:
                continue
            tag = TAG.match(a[3])
            stem = a[6].partition(':')[0]
            require(tag and stem and a[17] in SOURCES and a[18]=='241018' and a[15]==a[3] and not a[16]
                    and int(a[0])==ordinal and a[3].startswith(a[4]+'_'), 'unresolved TRAIN lineage')
            by_formula[a[5]] = Nominee(priority,ordinal,stem,tag[1],SOURCES[a[17]],int(a[7]),float(a[8]),float(a[12])==1.)
    require(count==2*(len(allowed)-512), 'incomplete triplets')
    initial = len(by_formula)
    for key in veto:
        by_formula.pop(key,None)
    return by_formula, dict(triplets=len(allowed), probe_parents=512, probe_formulas_removed=initial-len(by_formula),
                            unique_formulas=len(by_formula), candidate_rows=count)


def group(symbols, r):
    # Ordered mutually exclusive chemistry families: first matching class.
    family = next((name for name,group in CLASSES if not group.isdisjoint(symbols)), 'other')
    size = 'le12' if r.sites<=12 else '13-16' if r.sites<=16 else 'gt16'
    band = 'lt5' if r.peak<5 else '5-10' if r.peak<10 else '10-35'
    return '/'.join((r.temperature,size,band,family))


CLASSES = [('oxide',{'O'}),('halide',{'F','Cl','Br','I'}),('chalcogenide',{'S','Se','Te'}),
           ('pnictide',{'N','P','As','Sb','Bi'})]


def split(by_formula, stats):
    # Split by both the prototype label stem and independent AGM tag. Mixed
    # assignments are discarded, not repaired by consulting monitor support.
    available = Counter()
    candidates = []
    pool = Counter()
    for formula,r in by_formula.items():
        split_stem = rank('stem',r.stem)[0] < 85
        split_tag = rank('tag',r.tag)[0] < 85
        if split_stem!=split_tag:
            pool['cross_partition'] += 1
            continue
        if not r.unit or r.peak>35:
            pool['nonunit_or_above35'] += 1
            continue
        symbols = ELEMENT.findall(formula)
        if not split_stem:
            available.update(symbols)
        candidates.append((formula,split_stem))
    vocab = {s for s,n in available.items() if n>=MIN_FORMULAS}
    fit, monitor = defaultdict(list), defaultdict(list)
    for formula,is_eval in candidates:
        symbols = ELEMENT.findall(formula)
        if not vocab.issuperset(symbols):
            pool['unsupported_vocabulary'] += 1
            continue
        k = group(symbols,by_formula[formula])
        (monitor if is_eval else fit)[k].append(formula)
        pool['monitor_pool' if is_eval else 'fit_pool'] += 1
    require(sum(pool.values())==len(by_formula), 'split accounting')
    stats.update(partition=pool,species_support=available,vocabulary=sorted(vocab))
    return fit, monitor, vocab


def select(by_formula, stats):
    fit, monitor, vocab = split(by_formula, stats)
    # Largest remainders for a 256-frame block; no evaluation counts in the
    # quotas. Every larger tier and the holdout multiply this same histogram.
    n = sum(map(len,fit.values()))
    quota = {k:len(rows)*TIERS[0]//n for k,rows in fit.items()}
    keys = sorted(fit,key=lambda k:(-(len(fit[k])*TIERS[0]%n),k))
    for k in keys[:TIERS[0]-sum(quota.values())]:
        quota[k] += 1
    active = sorted(k for k in keys if quota[k])
    for k in active:
        require(len(fit[k])>=64*quota[k] and len(monitor[k])>=8*quota[k],
                ('insufficient support for frozen quotas',k,quota[k],len(fit[k]),len(monitor[k])))
        fit[k].sort(key=lambda s:rank('fit',s))
        monitor[k].sort(key=lambda s:rank('eval',s))
    # Deterministic species coverage within core capacity. Never inspect a
    # monitor structure to seed the vocabulary or resize a stratum.
    selected = defaultdict(set)
    covered = set()
    for s in sorted(vocab,key=lambda s:(stats['species_support'][s],s)):
        if s in covered:
            continue
        options = []
        for k in active:
            if len(selected[k])==quota[k]:
                continue
            for formula in fit[k]:
                if s in ELEMENT.findall(formula):
                    options.append((rank('fit',formula),k,formula))
                    break
        require(options, ('no core support',s))
        _,key,formula = min(options)
        selected[key].add(formula)
        covered.update(ELEMENT.findall(formula))
    require(covered==vocab,'incomplete core')
    train, eval_rows = [], []
    counts = {}
    for k in active:
        need = quota[k]
        ordered = sorted(selected[k]) + [s for s in fit[k] if s not in selected[k]]
        for i,s in enumerate(ordered[:64*need]):
            tier = next(t for t in TIERS if i*TIERS[0]<need*t)
            train.append((tier,rank('order',s),by_formula[s].ordinal,k))
        for s in monitor[k][:8*need]:
            eval_rows.append((0,rank('order',s),by_formula[s].ordinal,k))
        counts[k] = need
    stats.update(core_quota=counts,covered_cells=len(active),omitted_fit_cells=len(keys)-len(active))
    require(len(train)==TIERS[-1] and len(eval_rows)==EVAL, 'wrong selection size')
    return sorted(train)+sorted(eval_rows)


def main():
    os.umask(0o077)
    require(not FREEZE.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'fresh NFS CPU freeze required')
    pins = provenance()
    nominations,stats = nominate(pins)
    selection = select(nominations, stats)
    print('Partition',stats['partition'],'species',len(stats['vocabulary']),flush=True)
    with TemporaryDirectory(dir=HOME,prefix='.ceiling-freeze-') as tmp:
        stage = Path(tmp)
        stage.chmod(0o700)
        path = stage/'selection.csv'
        with path.open('x') as out:
            out.write('omat_ordinal,shell,stratum\n')
            for shell,_,ordinal,k in selection:
                out.write(f'{ordinal},{shell},{k}\n')
        manifest = dict(scope='OMat24 TRAIN-only T fitting ceiling; metadata freeze',script_sha256=digest(Path(__file__)),
                        seed=SEED.decode(),tiers=TIERS,eval_frames=EVAL,min_fit_formulas=MIN_FORMULAS,
                        sources=pins,selection_sha256=digest(path),**stats)
        save(stage/'freeze.json',manifest)
        for file in stage.iterdir():
            file.chmod(0o400)
        stage.rename(FREEZE)
        FREEZE.chmod(0o500)
    print(digest(FREEZE/'freeze.json'),'freeze.json',flush=True)


if __name__ == '__main__':
    main()
