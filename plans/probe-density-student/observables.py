"""Summarize physical observables from the force dumps of the timed model."""
import json
from pathlib import Path
import sys

import numpy as np
from fit_probe import ROOT, samples
from probe_density import wrapped


def collect(file,outputs):
    err = {k:[] for k in ("F","H","O","molecular_net_force","molecular_torque","energy_per_atom")}
    for i,(args,F,E,reg,fid) in enumerate(samples(file)):
        x,sp,ids,cell = args
        n=len(x)
        p=np.fromfile(outputs(i),dtype="<f8")
        assert len(p)==2+n*6
        d=p[2:2+3*n].reshape(-1,3)-F
        order=np.lexsort((sp=="H",ids)).reshape(-1,3)
        assert np.all(ids[order]==ids[order[:,:1]])
        arms=wrapped(x[order]-x[order[:,:1]],cell,np.linalg.inv(cell))
        com=np.average(arms,axis=1,weights=[15.999,1.008,1.008])
        values=(d,d[sp=="H"],d[sp=="O"],d[order].sum(axis=1),
                np.cross(arms-com[:,None,:],d[order]).sum(axis=1),(p[0]-E)/n)
        for key,z in zip(err,values):err[key].append(z)
    return {key:float(1000*np.sqrt(np.mean(np.array(z)**2))) for key,z in err.items()}


def main(out):
    src=ROOT/".tmp_o/ws_hub/water_data"
    result={}
    for tag in ("packed16","packed12"):
        result[tag]={}
        for name,path in (("valid",src/"valid.xyz"),("test",src/"teacher-test.xyz"),
                          ("fresh",ROOT/".tmp_o/design_local/fresh/fresh96637.xyz"),("close",src/"close_test.xyz")):
            result[tag][name]=collect(path,lambda i:out/f"{tag}_{name}{i}.bin")
    result["exact_validation"]=collect(src/"valid.xyz",lambda i:ROOT/f".tmp_o/design_dec5_exact/confirm/{i}_replay.bin")
    (out/"observables.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
