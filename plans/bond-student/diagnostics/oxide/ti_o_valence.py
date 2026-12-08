"""Fit equal-size Ti--O valence probes, conditioned on one versus two distinct Sr witnesses."""
import json
from pathlib import Path
import shared_oxygen_bending as control
from shared_oxygen import Scalar, switch, np, NPAIR, features as original


def valence(sp,pos,cell):
    pair,Ap,_=original(sp,pos,cell)
    n=len(sp)
    dr=pos[None,:,:]-pos[:,None,:]
    dr-=np.rint(dr@np.linalg.inv(cell))@cell
    r2=np.einsum("ijk,ijk->ij",dr,dr)
    ti,ox=np.nonzero((sp[:,None]==1)&(sp[None,:]==0)&(r2<2.65**2))
    sr=np.flatnonzero(sp==2)
    eid,si=np.nonzero((r2[ti[:,None],sr[None,:]]<4.2**2)&(r2[ox[:,None],sr[None,:]]<3.4**2))
    si=sr[si]
    x=dr[ti,ox]
    r=np.linalg.norm(x,axis=1)
    xx=x[eid]
    y=dr[ti[eid],si]
    dot=lambda a,b:np.einsum("ij,ij->i",a,b)
    vals=(dot(xx,xx),dot(y,y),dot(xx,y))
    X,Y,P=[Scalar(v,np.broadcast_to(np.eye(3)[i],(len(v),3))) for i,v in enumerate(vals)]
    Z=X+Y-2*P
    env=switch(Y,3.8,4.2)*switch(Z,2.96,3.4)
    c=P*(X*Y)**(-0.5)-3**(-0.5)
    hs=[env]+[env*c**k for k in (1,2,3)]
    hs.extend([h*s for h in hs[:2] for s in (Y**0.5-3.38,Z**0.5-2.76)])
    size=len(ti)
    sums=[np.bincount(eid,weights=h.v,minlength=size) for h in hs]
    t=np.clip((r*r-2.24**2)/(2.65**2-2.24**2),0,1)
    gate=(1-t)**3*(1+3*t+6*t*t)
    dgate=-30*t*t*(1-t)**2*2*r/(2.65**2-2.24**2)
    energy=[]
    A=[]
    defs=[(p,i,None) for i0 in (0,4) for p in (1,2) for i in range(i0,i0+4)]
    defs += [(p,l,m) for p in (1,2) for l,m in ((0,0),(0,1),(1,1),(1,2))]
    for power,l,m in defs:
        outer=gate*(r-1.95)**power
        douter=dgate*(r-1.95)**power+gate*power*(r-1.95)**(power-1)
        if m is None:
            s=sums[l]
            dh=hs[l].g
        else:
            # Remove diagonal terms exactly so each product uses two distinct Sr atoms.
            s=sums[l]*sums[m]-np.bincount(eid,weights=hs[l].v*hs[m].v,minlength=size)
            dh=((sums[m][eid]-hs[m].v)[:,None]*hs[l].g+
                (sums[l][eid]-hs[l].v)[:,None]*hs[m].g)
        energy.append(float(outer@s))
        vx=outer[eid,None]*(2*xx*dh[:,0,None]+y*dh[:,2,None])
        vy=outer[eid,None]*(2*y*dh[:,1,None]+xx*dh[:,2,None])
        gx=np.column_stack([np.bincount(eid,weights=vx[:,d],minlength=size) for d in range(3)])
        gx += (douter*s/r)[:,None]*x
        f=np.zeros((n,3))
        np.add.at(f,ti,gx)
        np.add.at(f,ox,-gx)
        np.add.at(f,ti[eid],vy)
        np.add.at(f,si,-vy)
        A.append(f.ravel())
    return np.concatenate([pair[:NPAIR],energy]),np.column_stack([Ap[:,:NPAIR]]+A),(len(ti),len(eid))


if __name__=="__main__":
    root=(Path(__file__).resolve().parents[4] / ".tmp_o")
    data=root/"ws_hub/data/sto"
    trainpath=data/"train.xyz"
    first=next(control.frames(trainpath,1))
    sp,pos,cell=first[:3]
    va,A,counts=valence(sp,pos,cell)
    d=np.random.default_rng(42).normal(size=pos.shape)
    d/=np.linalg.norm(d)
    h=2e-5
    num=(valence(sp,pos+h*d,cell)[0]-valence(sp,pos-h*d,cell)[0])/(2*h)
    analytic=-d.ravel()@A
    check=float(np.max(np.abs(num-analytic)))
    assert np.allclose(num,analytic,rtol=1e-4,atol=6e-7),check
    assert np.max(np.abs(A.reshape(len(sp),3,-1).sum(axis=0)))<1e-8
    control.features=valence
    train,nt,_=control.getstats(trainpath,1,False)
    valid,nv,_=control.getstats(data/"valid.xyz",1,False)
    gram=sum(g[0] for g in train.values())
    rhs=sum(g[1] for g in train.values())
    base=list(range(NPAIR))+list(range(NPAIR+24,len(rhs)))
    one=list(range(NPAIR,NPAIR+8))
    direct=list(range(NPAIR+8,NPAIR+16))
    cross=list(range(NPAIR+16,NPAIR+24))
    out={}
    study={"bend":base,"bend+one8":base+one,"bend+cross8":base+cross,
           "bend+one8+radial8":base+one+direct,"bend+one8+cross8":base+one+cross,
           "bend+one8+radial8+cross8":base+one+direct+cross}
    for k,idx in study.items():
        scale=np.sqrt(np.maximum(gram.diagonal()[idx],1e-14))
        normal=gram[np.ix_(idx,idx)]/(scale[:,None]*scale[None,:])
        w=np.linalg.solve(normal+1e-7*np.eye(len(idx)),rhs[idx]/scale)/scale
        def loss(rows):
            return 1000*np.sqrt(sum(max(0,yy-2*w@xy[idx]+w@xx[np.ix_(idx,idx)]@w) for xx,xy,yy,num in rows)/sum(r[3] for r in rows))
        out[k]={"columns":len(idx),"train_meV_A":loss(train.values()),"valid_meV_A":loss(valid.values()),
                "valid_by_trajectory":{tid:loss([r]) for tid,r in valid.items()}}
    out["metadata"]={"training_frames":nt,"validation_frames":nv,"max_directional_fd_discrepancy":check,
                     "first_frame_TiO_and_triplets":counts,"normalized_ridge":1e-7}
    (Path(__file__).parent/"force-valence.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:v.get("valid_meV_A") for k,v in out.items()},flush=True)
