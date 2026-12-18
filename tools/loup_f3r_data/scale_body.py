#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU streaming body proofs for G and scale additions, using integrity.cpp."""
import ctypes as c
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ase.data import covalent_radii,chemical_symbols

from scale_keys import HOME,b,require,pinned,sha

G=HOME/'loup-f3r-curated-v1'
OLD=HOME/'loup-f3r-integrity/v1/frames.csv'
HERE=Path(__file__).resolve().parent
PARSER='fb11c4675414eab31794ac6043dde0012af54f44bc7f384f674d0ece52bf0747'
LIB=Path.cwd()/'scale_validate.so'


def pins():
    return {f.name:sha(f) for f in (pinned(HERE/'integrity.cpp',PARSER),HERE/'scale_validate.cpp',Path(__file__),LIB)}


def cstrings(items):
    return (c.c_char_p*len(items))(*(s.encode() for s in items))


def scan(body,index,offset,count,head,removed,expected):
    verify=c.CDLL(str(LIB)).verify
    verify.argtypes=[c.c_char_p,c.c_char_p,c.c_long,c.c_long,c.c_int,c.c_bool]+[c.c_void_p]*5
    verify.restype=c.c_long
    digest=c.create_string_buffer(32)
    mic=bytearray(32*count)
    rc=verify(bytes(body),bytes(index),offset,count,head,bool(removed),cstrings(chemical_symbols),
              covalent_radii.ctypes.data,cstrings(removed),(c.c_char*len(mic)).from_buffer(mic),digest)
    require(rc==0 and digest.raw.hex()==expected,('integrity parse, frame hash or label gate',body.name,rc))
    print('Parsed',body.name,count,'TRAIN frames',flush=True)
    return mic


def prepare():
    config=json.loads(pinned(G/'curation.json',b.G).read_text())
    removed=[r['uid'] for r in config['removed']]
    require(len(set(removed))==6,'G removal list')
    with pinned(OLD,b.INDEX).open('rb') as f:
        f.readline()
        first=f.tell()
        for i in range(315282):
            f.readline()
        at=f.tell()
    path=Path('active.mic')
    with path.open('xb') as out, ThreadPoolExecutor(2) as pool:
        jobs=[]
        for head,key,n,start in ((0,'matpes',315276,first),(1,'omat24',1703885,at)):
            h=config['variants']['G'][key]
            require(h['frames']==n,'G frame count')
            jobs.append(pool.submit(scan,G/'G'/(key+'.xyz'),OLD,start,n,head,removed,h['sha256']))
        for job in jobs:
            out.write(job.result())
    receipt=dict(G_sha256=b.G,frames_sha256=b.INDEX,serialized_sha256=sha(path),code=pins())
    with Path('active.json').open('x') as out:
        out.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('G signature receipt',sha(Path('active.json')),flush=True)


if __name__=='__main__':
    prepare()
