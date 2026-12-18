#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only TRAIN preflight shared by the independent E24 and H72 releases."""

import argparse
import math
from pathlib import Path
import subprocess

import scale_preflight as sp
from scale_preflight import g, read_csv, require, save, sha256

ROOT = 'loup-f3r-rotate-proof'
PRIMARY = '161426b2af3afeef79daa7125f70ee8d2dbf9ed05a177f413dcf428d8349807b'
ARCHIVE = 'loup-f3r-scale-e24'
DRAW = Path(__file__).with_name('rotate_draw.cpp')
SEEDS = (42,43,44)
OUTPUTS = dict(input='rotate_input.bin',draw='rotate_draw.csv',uptake='rotate_uptake.csv',
               hist='rotate_hist.csv',census='capacity.csv')
HEADERS = ('common/extxyz_dataset.hpp','common/parent_draw.hpp')


def controls(root):
    frozen = root.parent/ARCHIVE
    old = sp.control(frozen)
    prep,manifest = sp.approved(frozen,old,PRIMARY)
    return old,prep,manifest


def compile_replay(root,gate):
    # The published sampler was an executable. Import only its frozen TRAIN
    # corpus and Stats declarations, not the old sampler or its main().
    raw,marker,_ = sp.DRAW.read_bytes().partition(b'\nstruct Audit {')
    require(marker and b'struct Stats {' in raw,'Unrecognized scale corpus declarations')
    with (root/'scale_corpus.hpp').open('xb') as f:
        f.write(raw)
        f.write(b'\n} // namespace\n')
    cmd = ['g++','-std=c++17','-O3','-pthread','-fopenmp','-D__host__=','-D__device__=','-D__forceinline__=inline',
           '-I'+str(gate),'-I'+str(root),str(DRAW.resolve()),'-o',str(root/'rotate_draw')]
    subprocess.run(cmd,check=True)
    return cmd


def check_replay(root):
    census = {Path(r['path']).name:r for r in read_csv(root/'capacity.csv')}
    rows = read_csv(root/'rotate_draw.csv')
    indexed = {(int(r['seed']),r['mode'],int(r['epoch'])):r for r in rows}
    require(len(rows)==len(indexed)==432,'Incomplete F/T draw proof')
    limits = []
    for seed in SEEDS:
        for epoch in range(1,73):
            f,t = (indexed[seed,m,epoch] for m in 'FT')
            # First visit is always the canonical G row. The first complete
            # deck ends inside E4; E1-3 are a deliberate common-data prefix.
            require(all(f[k]==t[k] for k in ('parent_fnv','slot_fnv','low_fnv','atoms','max_batch_atoms',
                                            'unique_ordinary_parents')) and (f['draw']==t['draw'])==(epoch<=3) and
                    (f['uid_fnv']==t['uid_fnv'])==(epoch<=3),'Unpaired parent replay or no rotation')
            if epoch>24:
                for r in (f,t):
                    prior = indexed[seed,r['mode'],epoch-24]
                    require(all(r[k]==prior[k] for k in ('parent_fnv','slot_fnv','low_fnv')),'Period drift')
        for m in 'FT':
            limits.append(sp.capacity(census,[indexed[seed,m,e] for e in range(1,73)],'M5'))
    cap = {k:max(r[k] for r in limits) for k in limits[0]}
    # Overcharge parent strings, order, configuration cursors and hash tables
    # on top of the original 5M native host heap and dual CSR allocations.
    cap['parent_allowance_bytes'] = 4*sp.GIB
    cap['min_available_gib'] += math.ceil(1.15*cap['parent_allowance_bytes']/sp.GIB)
    return cap


def prepare(root,gate):
    require(root.name==ROOT and not any((root/k).exists() for k in OUTPUTS.values()),'Fresh private proof root required')
    old,prep,manifest = controls(root)
    headers = {k:sha256(gate/k) for k in HEADERS}
    command = compile_replay(root,gate)
    sp.verify_data(root,manifest)
    args = [str(root/'rotate_draw'),str(root.parent/'loup-f3r-curated-v1'),str(root.parent/sp.RELEASE),
            str(root),' '.join(map(str,sp.covalent_radii[:90])),'72']
    species = list(map(int,subprocess.check_output(args,text=True).split()))
    require(all(species==old['fits'][f'G-{s}']['header']['species'] for s in SEEDS),'G vocabulary mismatch')
    require(headers=={k:sha256(gate/k) for k in HEADERS},'Changed native reader or sampler')
    require((root/OUTPUTS['input']).stat().st_size==4*(5000000+132598),'Incomplete private replay input')
    orders = {}
    for seed in SEEDS:
        for mode in 'FT':
            path = root/f'{mode}-{seed}.bin'
            require(path.stat().st_size==4*72*g.train.DRAW,'Incomplete private ordinal stream')
            orders[path.name]=sha256(path)
    cap = check_replay(root)
    packet = dict(primary=PRIMARY,release=prep['release'],boundary=prep['boundary'],curation=sp.CURATION,
        control=sp.CONTROL,epochs=72,period=24,parents=1474556,triplets=1073202,eligible={'F':1474560,'T':4137311},
        headers=headers,corpus=prep['audit_source'],corpus_declarations=sha256(root/'scale_corpus.hpp'),
        source=sha256(DRAW),script=sha256(Path(__file__)),binary=sha256(root/'rotate_draw'),compile=command,args=args,
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],orders=orders,capacity=cap,
        **{k:sha256(root/name) for k,name in OUTPUTS.items()})
    save(root/'proof.json',packet)
    print('CAPACITY',cap,flush=True)
    print('PROOF',sha256(root/'proof.json'))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('gate',type=Path,help='Source tree tools/loup_f_gate1; both headers must match final builds')
    args = cli.parse_args()
    prepare(args.root.resolve(),args.gate.resolve())
