"""Conservative residual-support lower bound and geometric applicability of cubic STO sites."""
import json
import re
from pathlib import Path
from shared_oxygen import frames, np, features, NPAIR, NFEATURE
from shared_oxygen_bending import getstats, bending

root=(Path(__file__).resolve().parents[4] / ".tmp_o")
data=root/"ws_hub/data/sto"


def geometry(sp,pos,cell):
    dr=pos[None,:,:]-pos[:,None,:]
    dr-=np.rint(dr@np.linalg.inv(cell))@cell
    r=np.linalg.norm(dr,axis=2)
    # First-shell distance changes and coordination; one cheap species-aware score per site.
    score=np.zeros(len(sp))
    for z,sz,r0,nnb in [(0,1,1.9525,2),(0,2,2.76125,4),(1,0,1.9525,6),(2,0,2.76125,12)]:
        ci=np.flatnonzero(sp==z)
        neighbors=r[ci][:,sp==sz]
        nearest=np.partition(neighbors,nnb-1,axis=1)[:,:nnb]
        score[ci]=np.maximum(score[ci],np.sqrt(np.mean((nearest-r0)**2,axis=1)))
    return r,score


def chart(sp,pos,cell):
    frac=pos@np.linalg.inv(cell)
    phase=np.angle(np.mean(np.exp(2j*np.pi*4*frac[sp==2]),axis=0))/(2*np.pi*4)
    site=np.rint((frac-phase)*8).astype(int)
    xyz=np.linalg.norm((frac-phase-site/8)@cell,axis=1)
    odd=(site%2).sum(axis=1)
    ok_type=(odd==np.select([sp==0,sp==1],[2,3],0))
    code=(site[:,0]%8)*64+(site[:,1]%8)*8+site[:,2]%8
    unique=np.bincount(code,minlength=512)[code]==1
    return [float(np.mean(ok_type&unique)),float(np.mean(ok_type&unique&(xyz<0.45))),
            float(np.all(ok_type&unique)),float(np.mean(xyz))]


def summary(path,select_temp=None):
    flags=None
    if select_temp is not None:
        with path.open() as fp:
            flags=[f"temperature_K={select_temp:.1f} " in line for line in fp if line.startswith("Lattice=")]
    rows=[chart(sp,pos,cell) for i,(sp,pos,cell,_,_) in enumerate(frames(path,1)) if flags is None or flags[i]]
    return {"frames":len(rows),"mean_atom_fraction_right_type_unique":np.mean(rows,axis=0)[0],
            "mean_atom_fraction_also_within_0.45A":np.mean(rows,axis=0)[1],
            "fraction_frames_all_atoms_right_unique":np.mean(rows,axis=0)[2],
            "mean_nearest_subgrid_distance_A":np.mean(rows,axis=0)[3]}


if __name__=="__main__":
    train,_,_=getstats(data/"train.xyz",1,False)
    gram=sum(g[0] for g in train.values())
    rhs=sum(g[1] for g in train.values())
    idx=list(range(NPAIR))+list(range(NFEATURE,len(rhs)))
    scale=np.sqrt(np.maximum(gram.diagonal()[idx],1e-14))
    wt=np.linalg.solve(gram[np.ix_(idx,idx)]/(scale[:,None]*scale[None,:])+1e-7*np.eye(len(idx)),rhs[idx]/scale)/scale
    quant=[0.99,0.98,0.95,0.9,0.8,0.7,0.5]
    scores=[[] for _ in range(3)]
    for sp,pos,cell,_,_ in frames(data/"train.xyz",1):
        _,s=geometry(sp,pos,cell)
        for z in range(3):
            scores[z].extend(s[sp==z])
    threshold=np.array([np.quantile(row,quant) for row in scores]).T
    sums=np.zeros((len(quant),6))
    residual2=[]
    n=0
    for sp,pos,cell,F,_ in frames(data/"valid.xyz",1):
        _,p,_=features(sp,pos,cell)
        _,b=bending(sp,pos,cell)
        prediction=(np.column_stack([p[:,:NPAIR],b])@wt).reshape(-1,3)
        r2=((prediction-F)**2).sum(axis=1)
        residual2.extend(r2)
        n+=len(sp)
        r,score=geometry(sp,pos,cell)
        for k,th in enumerate(threshold):
            active=score>th[sp]
            # Geometric support of selected corrections. One-hop definition is a candidate
            # support; for a smooth production gate, count EVERY atom in its gate support too.
            h1=np.any((r<3.6)&active[:,None],axis=0)
            mid=np.any((r<3.4)&active[:,None],axis=0)
            h2=np.any((r<3.6)&mid[:,None],axis=0)
            sums[k]+=[active.sum(),h1.sum(),r2[~h1].sum(),h2.sum(),r2[~h2].sum(),r2[~active].sum()]
    rms=lambda s:float(1000*np.sqrt(s/(3*n)))
    # Unconstrained oracle: exact force repair on arbitrary atoms, largest errors first.
    sorted2=np.sort(residual2)
    budget=3*n*(18.39e-3)**2
    leave=int(np.searchsorted(np.cumsum(sorted2),budget,side="right"))
    out={"base_meV_A":rms(sum(residual2)),"target_meV_A":18.39,"validation_atoms":n,
         "min_force_receiver_fraction_oracle":1-leave/n,
         "geometric_halos": [{"train_quantile":q,"active":row[0]/n,"fraction_r3.6":row[1]/n,
             "optimistic_floor_3.6":rms(row[2]),"fraction_path3.4_then3.6":row[3]/n,
             "optimistic_floor_2hop":rms(row[4]),"floor_without_halo":rms(row[5])} for q,row in zip(quant,sums)],
         "cubic_geometric_test":{"train":summary(data/"train.xyz"),"valid":summary(data/"valid.xyz"),
                                "5000K":summary(root/"md_ramp/data/sto/train_melt.xyz",5000.)}}
    (Path(__file__).parent/"correction-coverage.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)
