"""Fit the probe-density energy on teacher force labels and qualify frozen weights."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from probe_density import design, monomials, predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"plans/bond-student/diagnostics/water"))
from atomic import load, scan


def samples(path, training_size=0):
    rows = scan(path)
    if training_size and training_size < len(rows):
        chosen = []
        groups = [[i for i,(_,r) in enumerate(rows) if r==reg] for reg in ("target","hot","close")]
        target = np.array([.5,.25,.25])*training_size
        sizes = np.array([len(g) for g in groups])
        quota = np.minimum(target.astype(int),sizes)
        if training_size<1 or sizes.sum()<training_size:
            raise ValueError("Invalid training subset for target/hot/close samples.")
        while quota.sum()<training_size:
            quota[np.argmax(np.where(quota<sizes,target-quota,-np.inf))]+=1
        for ids,number in zip(groups,quota,strict=True):
            chosen.extend(ids[k] for k in np.linspace(0,len(ids)-1,number,dtype=int))
        rows = [rows[k] for k in sorted(chosen)]
    with path.open("rb") as f:
        for off,reg in rows:
            sp,x,cell,F,ids,fid = load(f,off)
            f.seek(off)
            f.readline()
            E = float(re.search(rb"REF_energy=([^ ]+)", f.readline())[1])
            yield (x,sp,ids,cell),F,E,reg,fid


def accumulate(path,training_size,weighted):
    n = len(monomials("coupled"))
    g = np.zeros((n,n))
    b = np.zeros(n)
    yy = 0.
    count = 0
    en = np.zeros(n)
    label = 0.
    ids = []
    start = time.perf_counter()
    for args,F,E,reg,fid in samples(path,training_size):
        e,A = design(*args)
        w = .03 if weighted and reg=="close" else 1.
        y = F.ravel()
        g += w*(A.T@A)
        b += w*(A.T@y)
        yy += w*(y@y)
        count += w*y.size
        # Set the additive energy constant after force fitting.
        en += e/(len(F)//3)
        label += E/(len(F)//3)
        ids.append(fid)
        if len(ids)%30==0:
            print(path.name,len(ids),round(time.perf_counter()-start,1),flush=True)
    return dict(g=g,b=b,yy=yy,count=count,en=en/len(ids),label=label/len(ids),ids=ids)


def error(stat,c):
    return 1000*np.sqrt(max(0,(stat["yy"]-2*c@stat["b"]+c@stat["g"]@c)/stat["count"]))


def evaluate(path,w):
    sq = np.zeros(3)
    count = np.zeros(3)
    for args,F,E,reg,fid in samples(path):
        ep,fp = predict(*args,w)
        e = (ep-E)/len(F)
        d = (fp-F)**2
        h = args[1]=="H"
        sq += [e**2,d[h].sum(),d[~h].sum()]
        count += [1,d[h].size,d[~h].size]
    return dict(frames=int(count[0]),energy_meV_atom=1000*np.sqrt(sq[0]/count[0]),
                force_meV_A=1000*np.sqrt(sq[1:].sum()/count[1:].sum()),
                hydrogen_meV_A=1000*np.sqrt(sq[1]/count[1]),oxygen_meV_A=1000*np.sqrt(sq[2]/count[2]))


def symmetry_checks(args,w):
    x,sp,ids,cell = args
    E,F = predict(*args,w)
    perm = np.random.default_rng(128).permutation(len(x))
    P,PF = predict(x[perm],sp[perm],ids[perm],cell,w)
    # General improper rotation and translation, plus wrapping and reordering atoms.
    Q,_ = np.linalg.qr(np.random.default_rng(217).normal(size=(3,3)))
    Q[:,0] *= -np.sign(np.linalg.det(Q))
    other,rot = predict(x@Q+[2.,-.8,4.],sp,ids,cell@Q,w)
    periodic_x = x.copy()
    periodic_x[::2] += cell[1]
    periodic_e, periodic_f = predict(periodic_x,sp,ids,cell,w)
    fd = []
    diff_weights = dict(w,offset_per_water=0.)
    for k,j in ((5,2),(27,1),(57,0),(84,1),(218,0),(340,2)):
        d = 2.e-5
        displaced = x.copy()
        displaced[k,j] += d
        positive = predict(displaced,sp,ids,cell,diff_weights)[0]
        displaced[k,j] -= 2*d
        negative = predict(displaced,sp,ids,cell,diff_weights)[0]
        fd.append(abs(-(positive-negative)/(2*d)-F[k,j]))
    return dict(permutation_max_force=float(np.max(abs(PF-F[perm]))),
                reflection_max_force=float(np.max(abs(rot-F@Q))),image_max_force=float(np.max(abs(periodic_f-F))),
                max_energy_delta_eV=max(abs(E-P),abs(E-other),abs(E-periodic_e)),
                net_force_eV_A=float(np.linalg.norm(F.sum(axis=0))),fd_max_eV_A=float(max(fd)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/".tmp_o/ws_hub/water_data")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--frames",type=int,default=540)
    p.add_argument("--fresh",type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    sets = []
    for split,name,size,weighted in (("train","train_aug.xyz",a.frames,True),("valid","valid.xyz",0,False)):
        cache = a.out/(split+".npz")
        if not cache.exists():
            np.savez(cache,**accumulate(a.data/name,size,weighted))
        sets.append(dict(np.load(cache)))
        expected = min(len(scan(a.data/name)),size) if size else len(scan(a.data/name))
        if len(sets[-1]["ids"]) != expected:
            raise ValueError(f"{cache} uses a different number of frames. Supply a fresh output directory.")
    tr,va = sets
    coupled = monomials("coupled")
    mono = len(monomials("basic"))
    variants = {"oxygen_only":[j for j,t in enumerate(coupled) if set(t)<=set(range(8))|{20}],
                "five_probe_quadratic":list(range(mono)),"five_probe_coupled":list(range(len(coupled)))}
    results = {}
    choices = []
    for k,index in variants.items():
        ix = np.array(index)
        gram = tr["g"][np.ix_(ix,ix)]
        sc = np.maximum(1e-8,np.sqrt(np.diag(gram)))
        sysmat = gram/sc[:,None]/sc[None,:]
        rhs = tr["b"][ix]/sc
        models = []
        for reg in (1e-10,1e-8,1e-6,1e-4):
            c = np.zeros(len(coupled))
            c[ix] = np.linalg.solve(sysmat+reg*np.eye(len(ix)),rhs)/sc
            models.append((error(va,c),reg,c))
        ev,reg,c = min(models,key=lambda row:row[0])
        record = {"coefficients":len(ix),"validation_force_meV_A":ev,"ridge":reg}
        results[k] = record
        choices.append((ev,k,c))
        print(k,record,flush=True)
    ev,k,c = min(choices,key=lambda row:row[0])
    w = dict(coef=c,offset_per_water=tr["label"]-tr["en"]@c,model="coupled",oriented=True)
    np.savez(a.out/"weights.npz",**w)
    data = {"training_frames":len(tr["ids"]),"validation_frames":len(va["ids"]),"variants":results,
            "selected":k}
    for key,path in (("validation",a.data/"valid.xyz"),("test",a.data/"teacher-test.xyz"),
                     ("close",a.data/"close_test.xyz"),("fresh",a.fresh)):
        if path is not None:
            data[key] = evaluate(path,w)
            print(key,data[key],flush=True)
    data["checks"] = symmetry_checks(next(samples(a.data/"valid.xyz"))[0],w)
    (a.out/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    print("checks",data["checks"],flush=True)


if __name__=="__main__":
    main()
