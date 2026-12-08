"""Count active and skinned donor-molecule neighbors on the archived 300 K cell."""
import gzip
import re
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
with gzip.open(root/"valid_0.xyz.gz","rt") as fp:
    n=int(fp.readline())
    header=fp.readline()
    rows=[fp.readline().split() for _ in range(n)]
assert [r[0] for r in rows]==["O","H","H"]*(n//3)
cell=np.fromstring(re.search('Lattice="([^"]+)',header).group(1),sep=" ").reshape(3,3)
xyz=np.array([r[1:4] for r in rows],dtype=float).reshape(-1,3,3)
d=xyz[:,None,:,None,:]-xyz[None,:,None,:,:]
d-=np.rint(d@np.linalg.inv(cell))@cell
squared=np.einsum("...k,...k->...",d,d)
def edges(rc):
    return ((squared>1e-10)&(squared<rc**2)).sum(axis=(2,3))
active,skin=edges(4.8),edges(5.65)
count=np.count_nonzero(skin)
print("molecules per receiver at 4.8 and 5.65 A",np.count_nonzero(active)/len(xyz),count/len(xyz))
print("fraction of skinned molecule pairs with zero active pairs",np.count_nonzero((skin>0)&(active==0))/count)
print("active and skinned atom pairs per stored molecule pair",active.sum()/count,skin.sum()/count)
