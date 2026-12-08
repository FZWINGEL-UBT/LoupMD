"""Fit a fully conservative water dimer network on CPU. No native student predictions.

The potential has 44 linear backbone terms plus a cutoff-weighted shared tanh bond
network. Atomic force loss trains its hidden weights with analytic mixed derivatives.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
from pathlib import Path
import time
import numpy as np
from atomic import SRC,load,scan
from nonlinear_geom import backbone,design_geom,scatter,transpose

HERE=Path(__file__).resolve().parent


def prepare(split,mode,tiny=False):
    p=SRC/{"train":"train_aug.xyz","valid":"valid.xyz","test":"teacher-test.xyz"}[split]
    seq=scan(p)
    if split=="train":
        rows=[]
        for reg,number in (("target",32),("hot",16),("close",16)):
            ids=[j for j,(_,r) in enumerate(seq) if r==reg]
            rows.extend(ids[k] for k in np.linspace(0,len(ids)-1,number,dtype=int))
    else:rows=range(len(seq))
    if tiny:rows=list(rows)[:3]
    out=[]
    with p.open("rb") as f:
        for j in rows:
            off,reg=seq[j];sp,x,cell,y,ids,fid=load(f,off)
            a,J,t,T,slots=design_geom(sp,x,cell,mode)
            be,B=backbone(sp,x,cell)
            out.append((a,J,t,T,slots,be,B,y.astype('f'),reg,fid))
    return out


def normal(frames):
    vals=np.concatenate([f[0][f[2]>.1] for f in frames])
    return vals.mean(0),np.maximum(vals.std(0),.12)


def transform(frames,center,scale):
    for a,J,*_ in frames:
        a-=center;a/=scale;J/=scale[None,:,None]


def hid(a,W,b):
    h=np.tanh(a@W+b)
    return h,1-h*h


def design(frame,W,b):
    a,J,t,T,slots,_,B,y,*_=frame
    h,dh=hid(a,W,b)
    # GEMM a BxDxK reshaped into a 2D batch. Derivative wrt each of the
    # local Cartesian coordinates of every hidden feature's energy.
    bj,jdim,coord=J.shape
    jdf=J.transpose(0,2,1).reshape(-1,jdim)@W
    g=jdf.reshape(bj,coord,-1)*(t[:,None]*dh)[:,None,:]+T[:,:,None]*h[:,None,:]
    F=scatter(g,slots,len(y)).reshape(len(y)*3,-1)
    return np.column_stack((B,F))


def readout(train,W,b,ridge):
    n=44+W.shape[1];gg=np.zeros((n,n));rhs=np.zeros(n)
    for frame in train:
        d=design(frame,W,b).astype('d');y=frame[7].ravel()
        wt=.03 if frame[8]=="close" else 1.
        gg+=wt*(d.T@d);rhs+=wt*(d.T@y)
    s=np.sqrt(np.maximum(np.diag(gg),1e-15))
    return (np.linalg.solve(gg/s[:,None]/s[None,:]+ridge*np.eye(n),rhs/s)/s).astype('f')


def predict(frame,W,b,coef,want_grad=False):
    a,J,t,T,slots,be,B,y,*_=frame
    h,dh=hid(a,W,b);cw=coef[44:]
    dhw=dh*cw
    gr=(t[:,None]*dhw)@W.T
    local=np.einsum("bk,bkc->bc",gr,J,optimize=False)+(h@cw)[:,None]*T
    F=scatter(local,slots,len(y))+(B@coef[:44]).reshape(-1,3)
    E=np.dot(be,coef[:44])+np.dot(t,h@cw)
    if not want_grad:return E,F
    res=(F-y)/y.size
    dual=transpose(res,slots)
    nu=np.sum(T*dual,1)
    v=np.einsum("bkc,bc->bk",J,dual,optimize=False)
    hz=nu[:,None]*dhw-2*(t[:,None]*(v@W))*h*dhw
    gw=a.T@hz+v.T@(t[:,None]*dhw)
    return gw,hz.sum(0)


def scores(frames,W,b,coef):
    agg={}
    for f in frames:
        _,F=predict(f,W,b,coef);res=F-f[7]
        old=agg.setdefault(f[8],np.zeros(2));old+=[res.size,np.sum(res.astype('d')**2)]
    agg["all"]=sum(agg.values())
    return {k:round(1000*np.sqrt(v[1]/v[0]),4) for k,v in agg.items()}


def finite_difference(mode,center,scale,W,b,coef):
    with (SRC/"train_aug.xyz").open("rb") as f: sp,x,cell,y,ids,fid=load(f,0)
    def at(x):
        a,J,t,T,slots=design_geom(sp,x,cell,mode)
        be,B=backbone(sp,x,cell)
        frame=(a.astype('d'),J.astype('d'),t,T,slots,be,B,y,"",fid)
        transform([frame],center,scale)
        return predict(frame,W.astype('d'),b.astype('d'),coef.astype('d'))
    _,F=at(x)
    vals=[]
    for ia in (0,1):
        xp=x.copy();xm=x.copy();dx=1e-3
        xp[ia,0]+=dx;xm[ia,0]-=dx
        df=(at(xm)[0]-at(xp)[0])/(2*dx)
        vals.append(float(abs(df-F[ia,0])))
    return vals


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("axis","control"),required=True)
    p.add_argument("--width",type=int,default=48)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--test-only",action="store_true")
    args=p.parse_args()
    save=HERE/f"bond_{args.mode}_h{args.width}_{'tiny' if args.tiny else 'fit'}.npz"
    if args.test_only:
        m=np.load(save);f=prepare("test",args.mode,args.tiny);transform(f,m["center"],m["scale"])
        print("locked teacher-test",scores(f,m["W"],m["b"],m["coef"]),flush=True);return
    ts=time.perf_counter()
    train=prepare("train",args.mode,args.tiny);valid=prepare("valid",args.mode,args.tiny)
    center,scale=normal(train);transform(train,center,scale);transform(valid,center,scale)
    rng=np.random.default_rng(20261205);dim=len(center)
    W=(rng.normal(size=(dim,args.width))*(.8/np.sqrt(dim))).astype('f')
    b=rng.uniform(-.6,.6,size=args.width).astype('f')
    mW=np.zeros_like(W);vW=mW.copy();mb=np.zeros_like(b);vb=mb.copy();step=0
    best=np.inf;coef=None
    print("prepared",args.mode,len(train),len(valid),"frames; invariant dims",dim,
          "trainable parameters",44+dim*args.width+2*args.width,flush=True)
    for epoch in range(args.epochs+1):
        if epoch>0:
            order=rng.permutation(len(train))
            for h0 in range(0,len(order),4):
                gw=np.zeros_like(W);gb=np.zeros_like(b);weight=0
                for id in order[h0:h0+4]:
                    frame=train[id];a,d=predict(frame,W,b,coef,True)
                    wt=.03 if frame[8]=="close" else 1.
                    gw+=a*wt;gb+=d*wt;weight+=wt
                step+=1;gw/=weight;gb/=weight
                mW=.9*mW+.1*gw;vW=.999*vW+.001*gw**2
                mb=.9*mb+.1*gb;vb=.999*vb+.001*gb**2
                lr=.0012 if epoch<=15 else .00055
                rate=lr*np.sqrt(1-.999**step)/(1-.9**step)
                W-=rate*mW/(np.sqrt(vW)+1e-8);b-=rate*mb/(np.sqrt(vb)+1e-8)
        if epoch%5==0 or epoch==args.epochs:
            coef=readout(train,W,b,2e-6)
            score=scores(valid,W,b,coef)
            print(epoch,"valid",score,"elapsed_s",round(time.perf_counter()-ts,1),flush=True)
            if score["all"]<best:
                best=score["all"];np.savez(save,center=center,scale=scale,W=W,b=b,coef=coef,epoch=epoch,validation=best)
    m=np.load(save)
    print("selected",args.mode,"epoch",m["epoch"],"validation",best,"energy/force FD abs eV/A",
          finite_difference(args.mode,center,scale,m["W"],m["b"],m["coef"]),flush=True)


if __name__=="__main__":main()
