#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent TRAIN-only CPU parser proof. Never changes the M3 or M5 inputs."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import struct
import subprocess

from curated import PARSER, checked, header, require, save, sha256

HOME = Path('/mnt/homes/zwingel')
DATA = HOME/'loup-f3r-dynamics-v1'
G = HOME/'loup-f3r-curated-e24'
G_PIN = '235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199'
GATE = HOME/'loup-f3r-angular-e24/src86/tools/loup_f_gate1'


def native(out, xyz):
    controls = checked(G/'results/curated_e24.json',G_PIN)['fits']
    species = controls['G-42']['header']['species']
    for seed in (42,43,44):
        name = f'G-{seed}'
        ckpt = G/'runs'/name/'epoch-0.loupf'
        require(sha256(ckpt)==controls[name]['initial'] and header(ckpt)['species']==species,'G vocabulary drift')
    require(sha256(GATE/'common/extxyz_dataset.hpp')==PARSER,'Changed native parser')
    src = Path(__file__).with_suffix('.cpp').resolve()
    binary = out/'dynamic_native'
    flags = ['-std=c++17','-O3','-pthread','-D__host__=','-D__device__=','-D__forceinline__=inline','-I'+str(GATE)]
    subprocess.run(['g++',*flags,src,'-o',binary],check=True)
    t = subprocess.check_output([binary,xyz,' '.join(map(str,species))])
    return csv.reader(io.StringIO(t.decode('ascii'))),dict(parser=PARSER,control=G_PIN,flags=flags,
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
        checker=sha256(src),binary=sha256(binary),transcript=hashlib.sha256(t).hexdigest(),species=species)


def proof(release_sha,out):
    pins = checked(DATA/'release.json',release_sha)['files']
    for k in ('index.csv','dynamic.xyz','lineage.csv'):
        require(sha256(DATA/k)==pins[k]['sha256'],k)
    xyz = DATA/'dynamic.xyz'
    out.mkdir()
    parsed,build = native(out,xyz)
    uid_hash,fp32,fp64 = (hashlib.sha256() for _ in range(3))
    frames=sites=low=high=down=largest=0
    mass=atom_mass=0.
    with (DATA/'index.csv').open(newline='') as f, xyz.open('rb',buffering=1<<20) as src:
        for i,(r,native_row) in enumerate(zip(csv.DictReader(f),parsed,strict=True)):
            index,n,l,h = map(int,native_row[:4])
            peak,weight = map(float,native_row[4:])
            require(i==index==int(r['frame']) and src.tell()==int(r['byte_offset']),f'frame order {i}')
            body = src.read(int(r['bytes']))
            require(hashlib.sha256(body).hexdigest()==r['frame_sha256'],f'changed bytes {i}')
            a = body.index(b'\n')
            b = body.index(b'\n',a+1)
            ids = re.findall(rb'(?:^|\s)sid=([^\s]+)',body[a+1:b])
            require(ids==[r['uid'].encode()] and int(body[:a])==n==int(r['sites']),f'identity at {i}')
            require((l,h)==(int(r['low_sites']),int(r['high_sites'])) and
                    math.isclose(peak,float(r['peak_eVA']),rel_tol=1e-12,abs_tol=1e-12),f'force mask {i}')
            expected = min(1.,(35/peak)**1.5) if peak else 1.
            require(weight==float(r['weight'])==float(format(expected,'.9g')),f'wrong loss weight {i}')
            uid_hash.update(ids[0]+b'\n')
            fp64.update(struct.pack('<d',weight))
            raw = struct.pack('<f',weight)
            fp32.update(raw)
            w, = struct.unpack('<f',raw)
            mass+=w; atom_mass+=w*n
            down+=w!=1; frames+=1; sites+=n; low+=l; high+=h; largest=max(largest,n)
        require(not src.read(1) and 0<frames<=83971 and sites<=1929439,'incomplete release or unexpected size')
    result = dict(scope='Optional dynamic TRAIN only; not part of M3/M5; native parser, no fit',release=release_sha,
        script=sha256(Path(__file__)),build=build,heads=['matpes','omat24'],head_id=1,add_to_vocab=False,
        labelled_efs_frames=frames,sites=sites,max_sites=largest,low_sites=low,high_sites=high,downweighted=down,
        uid_sha256=uid_hash.hexdigest(),weight_f64le_sha256=fp64.hexdigest(),weight_f32le_sha256=fp32.hexdigest(),
        sum_w_f32=mass,sum_nw_f32=atom_mass,files={k:pins[k]['sha256'] for k in ('dynamic.xyz','index.csv','lineage.csv')})
    save(out/'native.json',result)
    print('SIGNED',sha256(out/'native.json'),frames,sites,down,mass,atom_mass,fp32.hexdigest())


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('release_sha256')
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    require(out.parent==HOME and out.name.startswith('loup-f3r-dynamics-native-'),'Use separate, fresh audit root')
    proof(args.release_sha256,out)
