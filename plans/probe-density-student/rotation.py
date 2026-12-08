"""Check deployed force equivariance against the ordinary four-radial engine."""
import json
import re
import numpy as np
from packed_eval import OUT, DATA, run


def main():
    v=DATA/"valid.xyz"
    ids=[0,7,21,29]
    with v.open() as f:
        for i in range(30):
            n=int(f.readline()); header=f.readline(); rows=[f.readline().split() for _ in range(n)]
            if i not in ids:continue
            x=np.array([r[1:4] for r in rows],float)
            cell=np.fromstring(re.search(r'Lattice="([^"]+)',header)[1],sep=" ").reshape(3,3)
            rng=np.random.default_rng(501+i)
            rot,_=np.linalg.qr(rng.normal(size=(3,3)))
            if np.linalg.det(rot)<0:rot[:,0]*=-1
            perm=rng.permutation(n)
            y=(x@rot+np.array([.31,-.42,1.56]))[perm]
            head=re.sub(r'Lattice="[^"]+"','Lattice="'+" ".join(f"{u:.15g}" for u in (cell@rot).ravel())+'"',header)
            stress=np.array(json.loads(re.search(r'REF_stress="_JSON ([^"]+)"',head)[1]))
            head=re.sub(r'REF_stress="_JSON [^"]+"','REF_stress="_JSON '+json.dumps((rot.T@stress@rot).tolist())+'"',head)
            properties=re.search(r"Properties=(\S+)",head)[1].split(":")
            columns={}
            offset=0
            for name,size in zip(properties[::3],properties[2::3]):
                columns[name]=offset;offset+=int(size)
            file=OUT/f"rotate{i}.xyz"
            with file.open("w") as w:
                w.write(str(n)+"\n"+head)
                for j,k in enumerate(perm):
                    r=rows[k].copy()
                    r[1:4]=[f"{a:.14g}" for a in y[j]]
                    for field in ("momenta","REF_forces"):
                        c=columns[field]
                        r[c:c+3]=[f"{a:.14g}" for a in (np.array(r[c:c+3],float)@rot)]
                    w.write(" ".join(r)+"\n")
            for tag in ("stock","packed16","packed12"):
                rotation=[]
                for name,infile,index in (("base",v,i),("rot",file,0)):
                    prefix=OUT/f"equiv_{tag}_{name}_{i}"
                    dump=prefix.with_suffix(".bin")
                    run(tag,infile,{"LOUPT_RANK4_FRAME":str(index),"LOUPT_RANK4_DUMP":str(dump)},
                        ["--bench","1,1,1","--bench-steps","0"],prefix.with_suffix(".log"))
                    rotation.append(np.fromfile(dump,dtype="<f8")[2:2+3*n].reshape(-1,3))
                yield tag,1000*(rotation[1]-rotation[0][perm]@rot)


if __name__=="__main__":
    diffs={}
    for tag,d in main():diffs.setdefault(tag,[]).append(d)
    stats={tag:{"rms_meV_A":float(np.sqrt(np.mean(np.array(d)**2))),
                "max_meV_A":float(np.max(np.abs(d)))} for tag,d in diffs.items()}
    print(stats)
    (OUT/"rotation.json").write_text(json.dumps(stats,indent=2)+"\n")
