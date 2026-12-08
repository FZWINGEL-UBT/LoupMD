"""Delete paired H/O readout units using the loss increase from the native normal matrix."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
lab=Path(os.environ.get("LOUPT_PRUNE_WORK",ROOT/".tmp_o/design_local"))
folder=lab/"prune"
model=Path(os.environ.get("LOUPT_PRUNE_PARENT",ROOT/"plans/bond-student/weights/water_wave15_original.loupt"))
rows=model.read_text().splitlines()
start=next(i for i,s in enumerate(rows) if s.startswith("slots "))
end=next(i for i,s in enumerate(rows) if s.startswith("params "))
ns=int(rows[start].split()[1])
slots={name:tuple(map(int,(off,r,c))) for name,off,r,c in
       (row.split() for row in rows[start+1:start+1+ns])}
original=np.array(rows[end+1:],float)


def save(name,params,units):
    head=rows[:start+1]
    head[head.index("opt H2 32")]="opt H2 16"
    head[head.index("H2 32")]="H2 16"
    weights=[]
    for slot,(off,r,c) in slots.items():
        par=params[off:off+r*c].reshape(r,c)
        if slot=="W3":
            par=par[units,:]
        if slot in ("alpha2","u2"):
            par=par[:,units]
        head.append(f"{slot} {len(weights)} {par.shape[0]} {par.shape[1]}")
        weights.extend(f"{x:.17g}" for x in par.ravel())
    head.extend(rows[start+1+ns:end])
    (lab/(name+".loupt")).write_text("\n".join(head+[f"params {len(weights)}"]+weights)+"\n")


def main():
    with (folder/"head.normal").open("rb") as f:
        n=int(np.fromfile(f,"<i4",1)[0])
        ix=np.fromfile(f,"<i8",n)
        b=np.fromfile(f,"<f8",n)
        g=np.fromfile(f,"<f8",n*n).reshape(n,n)
        assert not f.read(1)
    np.testing.assert_array_equal(g,g.T)
    active=np.abs(np.diag(g))>1.e-16
    ix,b,g=ix[active],b[active],g[np.ix_(active,active)]
    off,sp,units=slots["u2"]
    assert sp==2 and units==32
    labels=np.arange(len(ix))
    group={h:np.flatnonzero(np.isin(ix,[off+h,off+units+h])) for h in range(units)}
    assert all(len(q)==2 for q in group.values())
    scale=np.sqrt(np.diag(g))
    M=g/np.outer(scale,scale)+0.001*np.eye(len(ix))
    inv=np.linalg.inv(M)
    summary={}
    for name,target in (("wave16imitate",False),("wave16teacher",True)):
        coeff=original[ix]*scale
        if target:
            coeff+=inv@(b/scale)
        remaining=np.ones(len(ix),bool)
        precision_inv=inv.copy()
        retained=list(group.keys())
        costs=[]
        while len(retained)>16:
            scores={}
            for h in retained:
                ids=group[h]
                scores[h]=float(coeff[ids]@np.linalg.solve(precision_inv[np.ix_(ids,ids)],coeff[ids]))
            take=min(scores,key=scores.get)
            ids=group[take]
            remaining[ids]=False
            active_ids=labels[remaining]
            A=precision_inv[np.ix_(active_ids,ids)]@np.linalg.inv(precision_inv[np.ix_(ids,ids)])
            coeff[active_ids]-=A@coeff[ids]
            precision_inv[np.ix_(active_ids,active_ids)]-=A@precision_inv[np.ix_(ids,active_ids)]
            coeff[ids]=0
            retained.remove(take)
            costs.append([take,scores[take]])
        adjusted=original.copy()
        adjusted[ix]=coeff/scale
        save(name,adjusted,retained)
        summary[name]=dict(retained=retained,removed=costs)
    # Magnitude-only transfer is a control for selecting and refitting in E/F/stress space.
    importance=np.linalg.norm(original[off:off+64].reshape(2,32),axis=0)
    kept=np.sort(np.argsort(importance)[-16:])
    save("wave16magnitude",original,kept)
    summary["wave16magnitude"]=dict(retained=kept.tolist())
    (folder/"selection.json").write_text(json.dumps(summary,indent=2))
    print({name:x["retained"] for name,x in summary.items()})


if __name__=="__main__":
    main()
