"""Repeat shared_oxygen.py with an all-site density and bending control on Ti and O."""
import argparse
import json
import math
from pathlib import Path
from shared_oxygen import NPAIR, NFEATURE, frames, features, np

# central species: [(neighbor species, switch-on, switch-off, radial linear center)]
SHELLS={1: [(0,2.24,2.65,1.95),(2,3.8,4.2,3.38)],
        0: [(1,2.24,2.65,1.95),(0,2.96,3.4,2.76),(2,2.96,3.4,2.76)]}
LMAX=4


def angular(u,r,ell):
    """Orthonormal Cartesian multi-indices whose dot product is (u.v)^ell."""
    powers=np.array([(a,b,ell-a-b) for a in range(ell+1) for b in range(ell+1-a)])
    norm=np.array([math.sqrt(math.factorial(ell)/math.prod(math.factorial(k) for k in row)) for row in powers])
    v=norm*np.prod(u[:,None,:]**powers[None,:,:],axis=2)
    du=np.zeros((len(u),len(norm),3))
    for ax in range(3):
        reduce=powers.copy()
        reduce[:,ax]=np.maximum(0,reduce[:,ax]-1)
        du[:,:,ax]=norm*powers[:,ax]*np.prod(u[:,None,:]**reduce[None,:,:],axis=2)
    dx=(du-np.einsum("ekd,ed->ek",du,u)[:,:,None]*u[:,None,:])/r[:,None,None]
    return v,dx


def bending(species,pos,cell):
    n=len(species)
    dr=pos[None,:,:]-pos[:,None,:]
    dr -= np.rint(dr@np.linalg.inv(cell))@cell
    rmat=np.linalg.norm(dr,axis=2)
    E=[]
    A=[]
    for z,bonds in SHELLS.items():
        ci=np.flatnonzero(species==z)
        channels=[]
        for sj,lo,hi,r0 in bonds:
            ii,j=np.nonzero((species[None,:]==sj)&(rmat[ci,:] < hi)&(rmat[ci,:]>1e-8))
            i=ci[ii]
            r=rmat[i,j]
            u=dr[i,j]/r[:,None]
            t=np.clip((r*r-lo*lo)/(hi*hi-lo*lo),0,1)
            gate=(1-t)**3*(1+3*t+6*t*t)
            dgate=-30*t*t*(1-t)**2*2*r/(hi*hi-lo*lo)
            for value,derivative in [(gate,dgate),(gate*(r-r0),gate+dgate*(r-r0))]:
                channels.append((i,j,r,u,value,derivative))
        for ell in range(LMAX+1):
            entries=[]
            for idx,(i,j,r,u,v,dv) in enumerate(channels):
                if idx%2==0:
                    ang,dang=angular(u,r,ell)
                M=np.zeros((n,ang.shape[1]))
                np.add.at(M,i,v[:,None]*ang)
                derivative=(v[:,None,None]*dang+ang[:,:,None]*dv[:,None,None]*u[:,None,:])
                entries.append((M,derivative,i,j))
            for ia,(ma,ja,i,j) in enumerate(entries):
                for ib in range(ia,len(entries)):
                    mb,jb,p,q=entries[ib]
                    E.append(np.sum(ma*mb))
                    v=np.einsum("ekd,ek->ed",ja,mb[i])
                    def incidence(ii,jj,f):
                        return np.column_stack([np.bincount(ii,weights=f[:,d],minlength=n)-
                                                np.bincount(jj,weights=f[:,d],minlength=n) for d in range(3)])
                    d=incidence(i,j,v)
                    if ia==ib:
                        d*=2
                    else:
                        d+=incidence(p,q,np.einsum("ekd,ek->ed",jb,ma[p]))
                    A.append(d.reshape(-1))
    return np.array(E),np.stack(A,axis=1)


def getstats(path,stride,check):
    groups={}
    fd=None
    count=0
    for iz,(sp,pos,cell,force,tid) in enumerate(frames(path,stride)):
        e0,a0,_=features(sp,pos,cell)
        e1,a1=bending(sp,pos,cell)
        if check and iz==0:
            d=np.random.default_rng(42).normal(size=pos.shape)
            d/=np.linalg.norm(d)
            h=2e-5
            num=(bending(sp,pos+h*d,cell)[0]-bending(sp,pos-h*d,cell)[0])/(2*h)
            ana=-d.ravel()@a1
            fd=float(np.max(np.abs(num-ana)))
            assert np.allclose(num,ana,rtol=1e-4,atol=6e-7),fd
            assert np.max(np.abs(a1.reshape(len(pos),3,-1).sum(axis=0)))<1e-8
        A=np.column_stack([a0,a1])
        y=force.ravel()
        if tid not in groups:
            groups[tid]=[np.zeros((A.shape[1],A.shape[1])),np.zeros(A.shape[1]),0.,0]
        sample=groups[tid]
        sample[0]+=A.T@A
        sample[1]+=A.T@y
        sample[2]+=float(y@y)
        sample[3]+=y.size
        count+=1
    print(path.name,count,"frames, fd:",fd,flush=True)
    return groups,count,fd


def solve(train,valid):
    gram=sum(g[0] for g in train.values())
    rhs=sum(g[1] for g in train.values())
    bend=list(range(NFEATURE,len(rhs)))
    pair=list(range(NPAIR))
    site6=list(range(NPAIR,NPAIR+6))
    extra=list(range(NPAIR+6,NPAIR+14))
    az=list(range(NPAIR+14,NFEATURE))
    study={"bend":pair+bend,"bend+one6":pair+bend+site6,
           "bend+one14":pair+bend+site6+extra,"bend+one6+azimuth8":pair+bend+site6+az,
           "bend+one14+azimuth8":pair+bend+site6+extra+az}
    out={}
    for label,idx in study.items():
        scale=np.sqrt(np.maximum(gram.diagonal()[idx],1e-14))
        normal=gram[np.ix_(idx,idx)]/(scale[:,None]*scale[None,:])
        wt=np.linalg.solve(normal+1e-7*np.eye(len(idx)),rhs[idx]/scale)/scale
        def loss(rows):
            return 1000*np.sqrt(sum(max(0, yy-2*wt@xy[idx]+wt@xx[np.ix_(idx,idx)]@wt) for xx,xy,yy,num in rows)/sum(r[3] for r in rows))
        out[label]={"columns":len(idx),"train_meV_A":loss(train.values()),"valid_meV_A":loss(valid.values()),
                    "valid_by_trajectory":{tid:loss([row]) for tid,row in valid.items()}}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=(Path(__file__).resolve().parents[4] / ".tmp_o")/"ws_hub/data/sto")
    p.add_argument("--train-stride",type=int,default=1)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    train,nt,fd=getstats(args.data/"train.xyz",args.train_stride,True)
    valid,nv,_=getstats(args.data/"valid.xyz",1,False)
    res=solve(train,valid)
    res["metadata"]={"training_frames":nt,"validation_frames":nv,"train_stride":args.train_stride,
                     "bending_fd_max_abs":fd,"LMAX":LMAX,"shells":SHELLS,"normalized_ridge":1e-7}
    out=json.dumps(res,indent=2)
    print(out)
    if args.out:
        args.out.write_text(out+"\n")
