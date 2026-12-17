#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Join Alexandria's public formula supplement to frozen private guards offline.

The CC BY 4.0 Alexandria OPTIMADE inputs and attribution are documented in
scale_public.py. No API contact, XYZ payload, or model prediction here.
"""
import argparse
import csv
import json
import os
import re
from collections import Counter,defaultdict
from itertools import islice
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.data import atomic_numbers

from scale_keys import HOME,PIN,manifest,b,require,pinned,sha

ROOT=HOME/'loup-f3r-scale-overlay-v1'
WBM='0cc144da28394b0f30e9f3c65c3f5967e07a24182f71fc58c5169bef924596a4'
PUBLIC='79e1dc509f9edd9e9db7a2d3e055fa94c9e23b51200523e505094a7b9a478575'


def canonical(form):
    pairs=re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)',form)
    symbols=[sym for sym,count in pairs]
    return (bool(pairs) and ''.join(a+n for a,n in pairs)==form and symbols==sorted(set(symbols)) and
            all(atomic_numbers.get(sym) for sym in symbols) and gcd(*(int(n) for sym,n in pairs))==1)


def identities():
    with pinned(HOME/'loup-f3r-alex25-meta1/ids.csv',b.BENCHMARK).open() as f:
        require(next(f).strip()=='# mat_id','ID schema')
        ids={s.strip() for s in f}
    mapped=defaultdict(set)
    with pinned(HOME/'loup-f2-data/pressure-hull/veto.csv',WBM).open() as f:
        rows=csv.reader(f)
        require(next(rows)==['parent','formula','tag'],'WBM schema')
        for p,form,tag in rows:
            mapped[p].add(form)
    require(len(ids)==214722 and len(mapped)==190101 and mapped.keys()<=ids,'public IDs changed')
    return ids,mapped


def read_supplement(rows,expected):
    require(next(rows)==['parent','reduced_formula'],'supplement schema')
    extra={}
    for p,form in rows:
        require(p in expected and p not in extra and canonical(form),'foreign, duplicate or unnormalized public mapping')
        extra[p]=form
    require(extra.keys()==expected,'partial supplement cannot authorize admissions')
    return extra


def load_overlay(pin):
    data=json.loads(pinned(ROOT/'manifest.json',pin).read_text())
    require(data['boundary_sha256']==PIN and data['script_sha256']==sha(Path(__file__)) and
            data['residual_ids']==24621 and data['benchmark_ids']==214722,'different overlay')
    forms=set(pinned(ROOT/'forms.txt',data['forms_sha256']).read_text().splitlines())
    require(len(forms)==data['forms'],'overlay count')
    return forms


def publish(supplement,digest):
    meta=manifest()
    ids,prior=identities()
    public=json.loads(pinned(Path(__file__).with_name('scale_public.json'),PUBLIC).read_text())
    missing=set(public['missing_ids'])
    known=ids-prior.keys()
    require(supplement.resolve().is_relative_to(HOME) and not ROOT.exists() and
            len(missing)==1 and missing<known and public['supplement']['sha256']==digest and
            not public['ambiguity'] and public['supplement']['rows']==len(known-missing),'public recovery scope')
    with pinned(supplement,digest).open() as f:
        extra=read_supplement(csv.reader(f),known-missing)
    hard=json.loads(pinned(HOME/b.BASE/'hard.json',meta['hard_sha256']).read_text())
    require(ids==set(hard['benchmark_ids']) and ids<=set(hard['parents']),'IDs not all blocked by primary guard')
    old=set(hard['forms'])
    require(all(v<=old for v in prior.values()),'prior benchmark formula missing from primary guard')
    forms=set(extra.values())
    g_forms=set(hard['g_forms'])
    del hard
    # Count prior mismatches separately: IDs may have multiple public aliases.
    # Reject conflicting new mappings rather than picking a preferred formula.
    stats=Counter(G_rows_prior_conflict=0,G_rows_supplement_ID=0,G_rows_unrecovered_ID=0)
    mapped=set()
    c=json.loads(pinned(HOME/'loup-f3r-curated-v1/curation.json',b.G).read_text())
    removed={r['uid'] for r in c['removed']}
    with pinned(HOME/'loup-f3r-integrity/v1/frames.csv',b.INDEX).open() as f:
        rows=csv.reader(f)
        next(rows)
        for r in islice(rows,2_019_167):
            if r[7] in removed:
                continue
            stats['G_rows']+=1
            p,form=r[8:10]
            if form in forms:
                stats['G_rows_supplement_formula']+=1
            if p in prior:
                stats['G_rows_prior_ID']+=1
                if form not in prior[p]:
                    stats['G_rows_prior_conflict']+=1
            if p in missing:
                stats['G_rows_unrecovered_ID']+=1
                require(form in old,'unrecovered public parent with unblocked G formula')
            if p in extra:
                mapped.add(p)
                stats['G_rows_supplement_ID']+=1
                require(form==extra[p],'conflict between public formula and active G parent')
    require(stats['G_rows']==2_019_161,'G membership')
    with pinned(HOME/b.BASE/'parents.csv',meta['parents_sha256']).open() as f:
        rows=csv.reader(f)
        next(rows)
        denied=sum(r[1] in forms for r in rows)
    with TemporaryDirectory(dir=HOME) as tmp:
        d=Path(tmp)/ROOT.name
        d.mkdir(mode=0o700)
        (d/'forms.txt').write_text(''.join(f+'\n' for f in sorted(forms)))
        report=dict(protocol='scale-v1-additive-public-denial',boundary_sha256=PIN,script_sha256=sha(Path(__file__)),
                    supplement_sha256=digest,benchmark_sha256=b.BENCHMARK,pressure_sha256=WBM,G_sha256=b.G,
                    benchmark_ids=len(ids),residual_ids=len(known),public_sha256=PUBLIC,unrecovered_ids=len(missing),
                    recovered_ids=len(extra),forms=len(forms),forms_sha256=sha(d/'forms.txt'),
                    new_veto_forms=len(forms-old),G_supplement_forms=len(forms&g_forms),G_residual_parents=len(mapped),
                    denied_static_authorizations=denied,remaining_static_authorizations=meta['active']-denied,**stats)
        (d/'manifest.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        d.rename(ROOT)
    pin=sha(ROOT/'manifest.json')
    require(load_overlay(pin)==forms,'overlay publication')
    print(report,pin,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('supplement',type=Path)
    p.add_argument('sha256')
    args=p.parse_args()
    os.umask(0o077)
    publish(args.supplement,args.sha256)
