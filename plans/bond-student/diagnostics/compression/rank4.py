"""Fit one radial subspace to the first-layer C1 blocks and materialize it in an 8-basis file."""
import hashlib
import os
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(os.environ.get("LOUPT_RADIAL_WORK",ROOT/".tmp_o/design_rank4"))
HERE.mkdir(parents=True,exist_ok=True)
SOURCE = Path(os.environ.get("LOUPT_RADIAL_PARENT",ROOT/"plans/bond-student/weights/water_both_widened_calibrated.loupt"))
DATA = Path(os.environ.get("LOUPT_RADIAL_TRAIN",ROOT/".tmp_o/ws_hub/water_data/train_aug.xyz"))
RC = 3.3
BLOCKS = [(l,receiver,sender) for l in range(3) for receiver in range(2) for sender in range(2)]


def read_weights():
    lines = SOURCE.read_text().splitlines()
    options = dict((w[1],w[2]) for line in lines if line.startswith("opt ") for w in [line.split()])
    assert float(options["rc1"]) == RC and float(options["warp"]) == 2 and int(options["nb"]) == 8
    for key in ("ron","rc_ang","basis_r2","l0","rad_rank","softnorm"):
        assert float(options[key]) == 0
    assert options["rc_pair"] == "s:" and "species 1 8" in lines
    first = next(i+1 for i,line in enumerate(lines) if line.startswith("params "))
    slots = [next(line for line in lines if line.startswith(f"C1_{l} ")).split() for l in range(3)]
    weights = []
    for name,offset,nrow,ncol in slots:
        assert (nrow,ncol)==("32","16")
        off = first+int(offset)
        weights.append(np.array(lines[off:off+512],float).reshape(2,2,8,16))
    return lines,first,slots,np.array(weights).reshape(12,8,16)


def radial(r):
    t = r/RC; x = 6*t/(1+2*t)-1; dx = 6/(RC*(1+2*t)**2)
    env = 1-21*t**5+35*t**6-15*t**7
    denv = -105*t**4*(1-t)**2/RC
    v = np.polynomial.chebyshev.chebvander(x,7)
    d = np.column_stack([np.polynomial.chebyshev.chebval(x,np.polynomial.chebyshev.chebder(c))
                         for c in np.eye(8)])
    return env[:,None]*v, denv[:,None]*v+(env*dx)[:,None]*d


def edge_metric():
    # Split the systematic train-only samples into disjoint fit and check frames.
    # Each physical pair contributes both directed edges. Close snapshots use the
    # same frame weight (0.03) as the original native objective.
    out = [np.zeros((3,12,8,8)) for _ in range(2)]
    counts = [dict(),dict()]
    with DATA.open() as stream:
        for frame in range(540):
            n=int(stream.readline()); head=stream.readline(); rows=[stream.readline() for _ in range(n)]
            if frame%6: continue
            subset=frame//6%2
            regime=re.search(r"regime=(\S+)",head)[1]
            weight=.03 if regime=="close" else 1.
            counts[subset][regime]=counts[subset].get(regime,0)+1
            cell=np.fromstring(re.search('Lattice="([^"]+)',head)[1],sep=" ").reshape(3,3)
            rows=[line.split() for line in rows]
            pos=np.array([line[1:4] for line in rows],float)
            sp=np.array([int(line[0]=="O") for line in rows],int)
            i,j=np.triu_indices(n,1)
            dr=(pos[j]-pos[i])@np.linalg.inv(cell)
            dist=np.linalg.norm((dr-np.rint(dr))@cell,axis=1)
            active=dist<RC
            i,j,dist=i[active],j[active],dist[active]
            ai=np.r_[sp[i],sp[j]]; aj=np.r_[sp[j],sp[i]]; dist=np.tile(dist,2)
            for recv in range(2):
                for send in range(2):
                    r=dist[(ai==recv)&(aj==send)]
                    v,d=radial(r)
                    gs=[v.T@v, d.T@d, (v/r[:,None]).T@(v/r[:,None])]
                    for l in range(3):
                        b=4*l+recv*2+send
                        w=weight*(2*l+1)
                        out[subset][0,b]+=w*gs[0]
                        out[subset][1,b]+=w*gs[1]
                        out[subset][2,b]+=w*(gs[1]+l*(l+1)*gs[2])
    return out,counts


def quadratic(g,c):
    return np.einsum("bnk,bnm,bmk->b",c,g,c)


def amplitudes(q,g,c):
    return np.array([np.linalg.solve(q.T@m@q,q.T@m@w) for m,w in zip(g,c)])


def optimize(q,g,c):
    last=np.inf
    for step in range(160):
        a=amplitudes(q,g,c)
        lhs=sum(np.kron(v@v.T,m) for m,v in zip(g,a))
        rhs=sum(m@w@v.T for m,w,v in zip(g,c,a))
        q=np.linalg.solve(lhs,rhs.ravel(order="F")).reshape(8,4,order="F")
        q=np.linalg.qr(q)[0]
        a=amplitudes(q,g,c)
        error=quadratic(g,c-q@a).sum()
        if abs(last-error)<1e-10*max(1.,error): break
        last=error
    return error,q,a,step+1


def score(pred,orig,metric):
    ans={}
    for name,g in zip(("value","radial_derivative","cartesian_jacobian"),metric):
        e,y=quadratic(g,pred-orig),quadratic(g,orig)
        ans[name]=float(np.sqrt(e.sum()/y.sum()))
        ans[name+"_by_l"]=np.sqrt(e.reshape(3,4).sum(1)/y.reshape(3,4).sum(1)).tolist()
    return ans


def emit(tag,q,a,c,lines,first,slots):
    new=lines.copy()
    pred=(q@a).reshape(3,512)
    for (_,off,_,_),w in zip(slots,pred):
        start=first+int(off)
        new[start:start+512]=[format(x,'.17g') for x in w]
    path=HERE/(tag+".loupt")
    path.write_text("\n".join(new)+"\n")
    assert new[:first]==lines[:first]
    assert new[first+1536:]==lines[first+1536:]
    np.savez(HERE/(tag+"_factors.npz"),radial_mix=q,per_block_coefficients=a,block_l_recv_send=BLOCKS)
    return path,pred.reshape(12,8,16)


def main():
    lines,first,slots,c=read_weights()
    u,s,_=np.linalg.svd(c.transpose(1,0,2).reshape(8,-1),full_matrices=False)
    svd=u[:,:4]; eye=np.eye(8)[:,:4]
    metric,counts=edge_metric()
    value,_,jac=metric[0]
    # Equal weight on total relative value and full Cartesian Jacobian squared errors.
    # A small isotropic coefficient prior regularizes unsampled near-origin directions.
    g=value/quadratic(value,c).sum()+jac/quadratic(jac,c).sum()+1e-4*np.eye(8)/np.sum(c*c)
    result=min([optimize(q,g,c) for q in (svd,eye)],key=lambda v:v[0])
    _,q,a,iterations=result
    records={}
    for name,basis,coef in [
        ("first4",eye,eye.T@c),("svd4",svd,svd.T@c),("edge4",q,a),
        ("first4_reproject",eye,amplitudes(eye,g,c)),
    ]:
        path,pred=emit(name,basis,coef,c,lines,first,slots)
        records[name]=dict(relative_coeff_rms=float(np.linalg.norm(pred-c)/np.linalg.norm(c)),
                           fit=score(pred,c,metric[0]),check=score(pred,c,metric[1]),
                           path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                singular_values=s.tolist(),species=["H","O"],coefficient_shape=[3,2,2,8,16],frames=counts,
                normalization="C1 acts on sums of Y_lm times Chebyshev radial; species-one-hot, no per-edge normalization; factors and rows remain pre-head-standardization",
                check_definition="45 train-only frames disjoint from the 45 geometry-fit frames. Edge RMS is on C1 fields before aggregation and includes zero force labels.",
                weights="sum_m Y^2=2l+1, full Jacobian includes both radial and l(l+1)/r^2 angular terms. Weight each close frame by .03.",
                iterations=iterations,models=records)
    (HERE/"rank4.json").write_text(json.dumps(report,indent=2))
    print("sampled frames",counts,"iterations",iterations)
    for k,r in records.items(): print(k,"coeff/value/dr/J",r['relative_coeff_rms'],*[r['check'][m] for m in ['value','radial_derivative','cartesian_jacobian']],flush=True)


if __name__=="__main__": main()
