"""Export the fitted shared 4x8 radial transform as native factored and ordinary NB4 files."""
import json
import numpy as np
from rank4 import HERE, read_weights


def parse(lines):
    a=next(j for j,s in enumerate(lines) if s.startswith("slots "))
    end=a+1+int(lines[a].split()[1])
    start=next(j for j,s in enumerate(lines) if s.startswith("params "))
    vectors=lines[start+1:]
    slots=[]
    for row in lines[a+1:end]:
        name,off,n,k=row.split()
        off,n,k=map(int,(off,n,k))
        assert off==sum(len(v) for _,_,_,v in slots)
        slots.append((name,n,k,vectors[off:off+n*k]))
    assert sum(len(v) for _,_,_,v in slots)==len(vectors)
    return lines[:a],slots,lines[end:start]


def export(mode,factored,external_basis=False):
    original,_,_,_=read_weights()
    header,old,standardization=parse(original)
    with np.load(HERE/f"{mode}_factors.npz") as f:
        wr=f["radial_mix"].T
        expected=f["per_block_coefficients"].reshape(3,2,2,4,16)
    assert np.max(np.abs(wr@wr.T-np.eye(4)))<1e-12
    header=[l.replace("opt rad_rank 0","opt rad_rank 4") if factored else
            ("nb 4" if l=="nb 8" else "opt nb 4" if l=="opt nb 8" else l) for l in header]
    if factored:
        header.insert(next(i for i,s in enumerate(header) if s.startswith("opt ")),"radrank 4")
        np.savetxt(HERE/"basis.txt",wr,fmt="%.17g")
    elif not external_basis:
        assert np.array_equal(wr,np.eye(8)[:4])
    new=[]
    for name,n,k,old_values in old:
        if name.startswith("C1_"):
            l=int(name[-1])
            new.append((name,16,16,[format(x,".17g") for x in expected[l].ravel()]))
            if l==2 and factored:
                new.append(("Wr",16,8,[format(x,".17g") for x in np.tile(wr,(4,1)).ravel()]))
        else:
            new.append((name,n,k,old_values))
    lines=header+[f"slots {len(new)}"]
    values=[]
    for name,n,k,v in new:
        assert n*k==len(v)
        lines.append(f"{name} {len(values)} {n} {k}");values.extend(v)
    out=HERE/("train_init.loupt" if factored else "compact4.loupt" if external_basis else "ordinary4.loupt")
    out.write_text("\n".join(lines+standardization+[f"params {len(values)}"]+values)+"\n")

    _,loaded,std=parse(out.read_text().splitlines())
    assert std==standardization
    data={name:np.array(v,float).reshape(n,k) for name,n,k,v in loaded}
    if factored:
        disk=data["Wr"].reshape(2,2,4,8)
        assert np.array_equal(disk,np.broadcast_to(np.loadtxt(HERE/"basis.txt"),disk.shape))
    elif external_basis:
        disk=np.broadcast_to(np.loadtxt(HERE/"basis.txt"),(2,2,4,8))
    else:
        disk=np.broadcast_to(np.eye(8)[:4],(2,2,4,8))
    dense=parse((HERE/(mode+".loupt")).read_text().splitlines())[1]
    diffs=[]
    for name,n,k,original_values in dense:
        if name.startswith("C1_"):
            from_file=np.array(original_values,float).reshape(2,2,8,16)
            compact=data[name].reshape(2,2,4,16)
            lifted=disk.swapaxes(-1,-2)@compact
            diffs.append(float(np.max(np.abs(from_file-lifted))))
        else:
            np.testing.assert_array_equal(data[name],np.array(original_values,float).reshape(n,k))
    assert max(diffs)<1e-12
    return {"file":out.name,"params":len(values),"disk_lift_max_abs_per_l":diffs}


if __name__=="__main__":
    results=[export("edge4",True),export("first4_reproject",False),export("edge4",False,True)]
    (HERE/"native_checks.json").write_text(json.dumps(results,indent=2))
    print(results)
