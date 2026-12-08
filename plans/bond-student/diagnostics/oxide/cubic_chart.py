"""Symmetry-tied pair-displacement force constants for a defect-free cubic STO chart."""
import json
from pathlib import Path
from shared_oxygen import Scalar, np, frames

A0=3.905
RI=5.55
root=(Path(__file__).resolve().parents[4] / ".tmp_o")
path=root/"ws_hub/data/sto"


def sites(sp,pos,cell):
    frac=pos@np.linalg.inv(cell)
    phase=np.angle(np.mean(np.exp(2j*np.pi*4*frac[sp==2]),axis=0))/(2*np.pi*4)
    g=np.rint((frac-phase)*8).astype(int)%8
    order=np.argsort(g@np.array([64,8,1]))
    assert len(set((g@np.array([64,8,1])).tolist()))==len(sp)
    assert np.all((g%2).sum(axis=1)==np.select([sp==0,sp==1],[2,3],0))
    return g[order],order


def chart_graph(sp,pos,cell):
    g,order=sites(sp,pos,cell)
    sp=sp[order]
    d=(g[None,:,:]-g[:,None,:]+4)%8-4
    rr=(d*d).sum(axis=2)
    i,j=np.nonzero(np.triu((rr*(A0/2)**2 < RI**2)&(rr>0),1))
    dd=d[i,j]
    u=dd/np.linalg.norm(dd,axis=1)[:,None]
    oxy=((sp[:,None]==0)&(g%2==0)).astype(float)
    O=oxy[i]+oxy[j]
    kind,labels=np.unique(np.column_stack([np.minimum(sp[i],sp[j]),np.maximum(sp[i],sp[j]),rr[i,j],
                                           (O*dd**2).sum(axis=1),(oxy[i]*oxy[j]).sum(axis=1)]),
                          axis=0,return_inverse=True)
    return g,i,j,u,O,dd,labels,len(kind)


def basis(sp,pos,cell,graph):
    g,i,j,u,O,dd,lab,nkind=graph
    actual,order=sites(sp,pos,cell)
    assert np.array_equal(actual,g)
    pos=pos[order]
    L,_,V=np.linalg.svd(cell)
    rot=L@V
    dx=pos[j]-pos[i]
    dx-=np.rint(dx@np.linalg.inv(cell)-dd/8)@cell
    z=dx@rot.T-dd*(A0/2)
    dot=lambda a,b: np.einsum("ij,ij->i",a,b)
    Z=z*z
    q=Scalar(Z.sum(axis=1),2*z)
    p=Scalar(dot(z,u),u)
    t=Scalar(dot(Z,u*u),2*z*u*u)
    qo=Scalar(dot(Z,O),2*z*O)
    po=Scalar(dot(z,O*u),O*u)
    c3=Scalar(dot(z**3,u),3*Z*u)
    c4=Scalar((z**4).sum(axis=1),4*z**3)
    terms=[q,p*p,t,qo,po*po,po*p, p**3,p*q,p*t,p*qo,po*q,po**3,p*p*po,c3,
           p**4,q*q,p*p*q,p*p*t,p*p*qo,po*po*q,q*t,c4,qo*qo,po**4]
    n=len(sp)
    d=np.zeros((n,3,len(terms)*nkind))
    e=np.zeros((len(terms),nkind))
    for k,h in enumerate(terms):
        e[k]=np.bincount(lab,weights=h.v,minlength=nkind)
        grad=h.g@rot
        for axis in range(3):
            deriv=(np.bincount(i*nkind+lab,weights=grad[:,axis],minlength=n*nkind)-
                   np.bincount(j*nkind+lab,weights=grad[:,axis],minlength=n*nkind))
            d[:,axis,k*nkind:(k+1)*nkind]=deriv.reshape(n,nkind)
    return e.ravel(),d[np.argsort(order)].reshape(3*n,-1)


def collect(file,graph):
    groups={}
    for ix,(sp,pos,cell,F,tid) in enumerate(frames(file,1)):
        e,A=basis(sp,pos,cell,graph)
        y=F.ravel()
        if tid not in groups:
            groups[tid]=[np.zeros((A.shape[1],A.shape[1])),np.zeros(A.shape[1]),0.,0]
        row=groups[tid]
        row[0]+=A.T@A
        row[1]+=A.T@y
        row[2]+=float(y@y)
        row[3]+=y.size
    return groups


if __name__=="__main__":
    sp,pos,cell,*_=next(frames(path/"train.xyz",1))
    graph=chart_graph(sp,pos,cell)
    e,A=basis(sp,pos,cell,graph)
    d=np.random.default_rng(42).normal(size=pos.shape)
    d/=np.linalg.norm(d)
    h=2e-5
    fd=(basis(sp,pos+h*d,cell,graph)[0]-basis(sp,pos-h*d,cell,graph)[0])/(2*h)
    error=float(np.max(np.abs(fd+d.ravel()@A)))
    assert error<1e-6
    rot=np.linalg.qr(np.random.default_rng(71).normal(size=(3,3)))[0]
    er,ar=basis(sp,pos@rot+np.array([1.3,1.9,-2.2]),cell@rot,graph)
    covmax=float(np.max(np.abs(np.einsum("ndk,da->nak",A.reshape(len(sp),3,-1),rot)-ar.reshape(len(sp),3,-1))))
    assert covmax<1e-7 and np.allclose(e,er)
    train=collect(path/"train.xyz",graph)
    valid=collect(path/"valid.xyz",graph)
    gram=sum(g[0] for g in train.values())
    rhs=sum(g[1] for g in train.values())
    out={}
    for label,q in [("harmonic",6),("harmonic+cubic",14),("harmonic+cubic+quartic",24)]:
        idx=np.arange(q*graph[-1])
        scale=np.sqrt(np.maximum(gram.diagonal()[idx],1e-14))
        normal=gram[np.ix_(idx,idx)]/(scale[:,None]*scale[None,:])
        w=np.linalg.solve(normal+1e-7*np.eye(len(idx)),rhs[idx]/scale)/scale
        def loss(rows):
            return 1000*np.sqrt(sum(max(0,yy-2*w@xy[idx]+w@xx[np.ix_(idx,idx)]@w) for xx,xy,yy,num in rows)/sum(r[3] for r in rows))
        out[label]={"columns":len(idx),"train_meV_A":loss(train.values()),"valid_meV_A":loss(valid.values()),
                    "valid_by_trajectory":{tid:loss([r]) for tid,r in valid.items()}}
    out["metadata"]={"training_frames":366,"validation_frames":30,"fd_max":error,"rot_trans_covariance_max":covmax,
                     "ideal_shell_cutoff_A":RI,"reference_lattice_constant_A":A0,"classes":graph[-1],
                     "unique_pair_bonds":len(graph[1]),"normalized_ridge":1e-7}
    print(json.dumps(out,indent=2))
    (Path(__file__).parent/"cubic-chart.json").write_text(json.dumps(out,indent=2)+"\n")
