"""Screen the same density fields as a correction to shorter-range native students."""
import json
import sys
from pathlib import Path

import numpy as np
from fit_probe import ROOT, design, samples


def main(out):
    models = ("p43cal","p45e160")
    grams = [np.load(out/(name+".npz"))["g"] for name in ("train","valid")]
    results = {}
    for si,(split,xyz) in enumerate((("train","train_aug.xyz"),("valid","valid.xyz"))):
        parents = [np.fromfile(ROOT/".tmp_o/design_compact/qualify"/tag/(split+".fp32.F.f64"),dtype="<f8") for tag in models]
        rhs = np.zeros((grams[si].shape[0],len(models)))
        yy = np.zeros(len(models))
        base = count = 0
        for args,F,_,reg,_ in samples(ROOT/".tmp_o/ws_hub/water_data"/xyz):
            _,A = design(*args)
            d = F.reshape(-1,1)-np.column_stack([a[base:base+F.size] for a in parents])
            base += F.size
            wt = .03 if si==0 and reg=="close" else 1.
            rhs += wt*(A.T@d)
            yy += wt*np.sum(d*d,axis=0)
            count += wt*F.size
        assert all(len(a)==base for a in parents)
        if si==0:
            scale = np.maximum(1e-8,np.sqrt(np.diag(grams[0])))
            scgram = grams[0]/scale[:,None]/scale[None,:]
            coef = {r:np.linalg.solve(scgram+r*np.eye(len(scale)),rhs/scale[:,None])/scale[:,None]
                    for r in (1e-8,1e-6,1e-4)}
        else:
            for j,tag in enumerate(models):
                choices = [(1000*np.sqrt((yy[j]-2*c[:,j]@rhs[:,j]+c[:,j]@grams[1]@c[:,j])/count),r)
                           for r,c in coef.items()]
                best,ridge = min(choices)
                results[tag] = dict(native_baseline=1000*np.sqrt(yy[j]/count),native_plus_probes=best,
                                    regularization=ridge)
    print(json.dumps(results,indent=2))
    (out/"residual.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
