#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
from tempfile import TemporaryDirectory
from scale_x3_audit import span,HOME,require,prefix_hash,sha,Sequence


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('unsafe X3 slice')


def main():
    row=dict(file='dynamic.xyz',source='train/dynamic.xyz',source_frame=0,start=11,frames=4,head='omat24')
    args=('dynamic.xyz',4,11,HOME/'train/dynamic.xyz')
    span(row,*args)
    for key,value in (('file','protected.xyz'),('source','elsewhere/dynamic.xyz'),('source_frame',1),
                      ('start',10),('start',12),('head','matpes'),('frames',3)):
        reject(span,row|{key:value},*args)
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        p=Path(temp)/'all'
        q=Path(temp)/'prefix'
        p.write_bytes(b'ABCDEF')
        q.write_bytes(b'ABCD')
        require(prefix_hash(p,4)==sha(q),'changed prefix commitment')
        reject(prefix_hash,p,6)
        reject(prefix_hash,p,7)
    ordered,changed,reversed_rows=Sequence(),Sequence(),Sequence()
    for seq,pairs in ((ordered,[('A',1),('B',1)]),(changed,[('A',1),('B',.9)]),(reversed_rows,[('B',1),('A',1)])):
        for uid,w in pairs:
            r=['']*13
            r[3],r[12]=uid,w
            seq.append(r)
    require(ordered.weight.digest()!=changed.weight.digest() and ordered.uid.digest()!=reversed_rows.uid.digest(),
            'lost training weight or UID order')
    print('X3 head routing, prefix bounds, source offsets, UID order and weight controls passed')


if __name__=='__main__':
    main()
