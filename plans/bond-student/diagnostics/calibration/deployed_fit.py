"""Fit the water pair response in the deployed spline basis, using deployed training forces."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import re
import sys
import json
import numpy as np

repo=Path(__file__).resolve().parents[4]
lab=repo/".tmp_o/design_local"
tmp=lab.parent
out=Path(os.environ.get("LOUPT_DEPLOYED_WORK",lab/"dgfit"))
original=repo/"plans/bond-student/weights/water_wave15_original.loupt"
os.environ["LOUPT_PAIR_CHECKPOINT"]=str(original)
os.environ["LOUPT_PAIR_EFS"]=str(tmp/"design_wave15/efs_wave")
os.environ["LOUPT_PAIR_OUT"]=str(lab/"wavefit")
sys.path.insert(0,str(repo/"plans/bond-student/diagnostics/calibration"))
import fused_tail as geom
from balanced import load,objective,write_model,score

analytic=geom.basis
interval=geom.RC**2/128
r=np.sqrt(np.arange(129)*interval)
val,der=analytic(r)
val[-1]=0
der[0]=der[-1]=0
der[1:]*=interval/(2*r[1:,None])
c=3*(val[1:]-val[:-1])-2*der[:-1]-der[1:]
d=2*(val[:-1]-val[1:])+der[:-1]+der[1:]

def response(radius):
    coord=radius**2/interval
    j=np.minimum(127,coord.astype(int))
    t=(coord-j)[:,None]
    return (val[j]+t*(der[j]+t*(c[j]+t*d[j])),
            2*radius[:,None]/interval*(der[j]+t*(2*c[j]+3*t*d[j])))

geom.basis=response
sample=json.loads((out/"selection.json").read_text())
tr=load("train")
(_,_,ge,ze,gs,zs),w=objective(tr)
gf=np.zeros_like(ge)
zf=np.zeros_like(ze)
ss=0.
with np.load(tmp/"design_wave15/efs_wave/train.fp32.npz") as packed:
    truth=packed["F_ref"].reshape(540,648,3)
    fp32=packed["F_pred"].reshape(truth.shape)
    ids=packed["frame_id"]
with (out/"train48.xyz").open() as f:
    for j,(idx,reg,fid) in enumerate(sample):
        n=int(f.readline()); header=f.readline()
        assert ids[idx]==fid and n==648
        atoms=[f.readline().split(maxsplit=4)[:4] for _ in range(n)]
        cell=np.fromstring(re.search(r'Lattice="([^"]+)',header)[1],sep=" ").reshape(3,3)
        A,_,_=geom.features(np.array([a[1:] for a in atoms],float),cell,np.array([a[0]=="O" for a in atoms],int))
        arr=np.fromfile(out/f"{j:02}.f64","<f8")[2:].reshape(2,n,3)
        assert np.sqrt(np.mean((fp32[idx]-arr[1])**2))<5e-5
        residual=(truth[idx]-arr[0]).ravel()
        weight=w[idx]*np.sum(tr["regime"]==reg)/sum(s[1]==reg for s in sample)
        gf+=weight*(A.T@A)
        zf+=weight*(A.T@residual)
        ss+=weight*(residual@residual)
gf/=ss; zf/=ss
G=gf+.001*ge+.001*gs
rhs=zf+.001*ze+.001*zs
penalty=np.diag(G)*np.tile(1+(np.arange(geom.NMAX)/8)**4,3)
delta=np.linalg.solve(G+np.diag(.0001*penalty),rhs)
shift=float(np.average(tr["e"]@delta-tr["ye"],weights=w))
write_model(delta,shift,geom.NMAX,out/"deployed_pair.loupt")
(out/"fit.json").write_text(json.dumps({s:score(load(s),delta,shift) for s in ("train","valid","test")},indent=2))
