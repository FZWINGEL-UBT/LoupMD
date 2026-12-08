"""Fit an oxygen-centered nonlinear cooperative readout on axis-conditioned bond sums."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import time
import numpy as np
from nonlinear import HERE, SRC,scan,load,backbone,design_geom,scatter,transpose,transform,design,hid


def collect(split,mode,tiny,nt,gram):
    p=SRC/{"train":"train_aug.xyz","valid":"valid.xyz","test":"teacher-test.xyz"}[split]
    seq=scan(p);rows=range(len(seq))
    if split=="train":
        rows=[]
        for reg,number in (("target",nt//2),("hot",nt//4),("close",nt//4)):
            ids=[j for j,(_,r) in enumerate(seq) if r==reg]
            rows.extend(ids[k] for k in np.linspace(0,len(ids)-1,number,dtype=int))
    if tiny:rows=list(rows)[:3]
    out=[]
    with p.open("rb") as f:
        for j in rows:
            off,reg=seq[j];sp,x,cell,y,ids,fid=load(f,off)
            geom,site=design_geom(sp,x,cell,mode,"gram" if gram else True)
            be,B=backbone(sp,x,cell)
            out.append(((*geom,be,B,y.astype('f'),reg,fid),site))
    return out


def prep(frames,center,scale,dimer):
    for i,(f,(s,jl,jr,l,r)) in enumerate(frames):
        transform([f],dimer["center"],dimer["scale"])
        s-=center;s/=scale;jl/=scale[None,:,None];jr/=scale[None,:,None]
        # Keep the bond head's hidden directions and refit its output weights
        # together with the backbone and the cooperative site head.
        fs=design(f,dimer["W"],dimer["b"])
        frames[i]=(f[4],fs,f[7],f[8],s,jl,jr,l,r)


def response(frame,W,b):
    slots,fs,y,reg,s,jl,jr,l,r=frame
    h,dh=hid(s,W,b)
    m,k,nd=jl.shape
    lW=(jl.transpose(0,2,1).reshape(-1,k)@W).reshape(m,nd,-1)
    rW=(jr.transpose(0,2,1).reshape(-1,k)@W).reshape(m,nd,-1)
    part=lW*dh[l,None,:]+rW*dh[r,None,:]
    val=scatter(part,slots,len(y)).reshape(y.size,-1)
    return np.column_stack((fs,val))


def coef_fit(train,W,b):
    n=train[0][1].shape[1]+W.shape[1];gg=np.zeros((n,n));rhs=np.zeros(n)
    for f in train:
        x=response(f,W,b).astype('d');wt=.03 if f[3]=="close" else 1.
        gg+=wt*x.T@x;rhs+=wt*x.T@f[2].ravel()
    scale=np.sqrt(np.maximum(np.diag(gg),1e-12))
    return (np.linalg.solve(gg/scale[:,None]/scale[None,:]+2e-6*np.eye(n),rhs/scale)/scale).astype('f')


def forward(f,W,b,coef,grad):
    slots,fs,y,reg,s,jl,jr,l,r=f
    h,dh=hid(s,W,b);cw=coef[fs.shape[1]:];dhw=dh*cw
    gs=dhw@W.T
    part=np.einsum("bk,bkc->bc",gs[l],jl)+np.einsum("bk,bkc->bc",gs[r],jr)
    F=scatter(part,slots,len(y))+(fs@coef[:fs.shape[1]]).reshape(-1,3)
    if not grad:return F
    res=(F-y)/y.size;du=transpose(res,slots)
    v=np.zeros_like(s);np.add.at(v,l,np.einsum("bkc,bc->bk",jl,du));np.add.at(v,r,np.einsum("bkc,bc->bk",jr,du))
    hz=-2*h*dhw*(v@W)
    return s.T@hz+v.T@dhw,hz.sum(0)


def score(frames,W,b,coef):
    stats={}
    for f in frames:
        res=forward(f,W,b,coef,False)-f[2]
        value=stats.setdefault(f[3],np.zeros(2));value+=[res.size,np.sum(res.astype('d')**2)]
    stats["all"]=sum(stats.values())
    return {k:round(1000*np.sqrt(v[1]/v[0]),4) for k,v in stats.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True);p.add_argument("--width",type=int,default=48)
    p.add_argument("--dimer-width",type=int,default=48);p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--train-frames",type=int,default=64);p.add_argument("--tiny",action="store_true");p.add_argument("--test-only",action="store_true");p.add_argument("--gram",action="store_true")
    args=p.parse_args();start=time.perf_counter()
    dimer=np.load(HERE/f"bond_{args.mode}_h{args.dimer_width}_fit.npz")
    save=HERE/f"site_{args.mode}_{args.dimer_width}_{args.width}_{args.train_frames}{'_gram' if args.gram else ''}{'_tiny' if args.tiny else ''}.npz"
    if args.test_only:
        m=np.load(save);f=collect("test",args.mode,args.tiny,args.train_frames,args.gram);prep(f,m["center"],m["scale"],dimer)
        print("locked teacher-test",score(f,m["W"],m["b"],m["coef"]),flush=True);return
    train=collect("train",args.mode,args.tiny,args.train_frames,args.gram);v=collect("valid",args.mode,args.tiny,args.train_frames,args.gram)
    fields=np.concatenate([f[1][0] for f in train])
    center=fields.mean(0);scale=np.maximum(fields.std(0),.15)
    prep(train,center,scale,dimer);prep(v,center,scale,dimer)
    rng=np.random.default_rng(20261205);dim=len(center);W=(rng.normal(size=(dim,args.width))*(.8/np.sqrt(dim))).astype('f')
    b=rng.uniform(-.6,.6,size=args.width).astype('f');mW=np.zeros_like(W);vW=mW.copy();mb=np.zeros_like(b);vb=mb.copy()
    best=np.inf;coef=None;step=0
    print("prepared site frames",len(train),len(v),"site dimensions",dim,flush=True)
    for epoch in range(args.epochs+1):
        if epoch>0:
            order=rng.permutation(len(train))
            for h0 in range(0,len(order),4):
                gw=np.zeros_like(W);gb=np.zeros_like(b);weight=0
                for id in order[h0:h0+4]:
                    frame=train[id];a,d=forward(frame,W,b,coef,True)
                    wt=.03 if frame[3]=="close" else 1.
                    gw+=wt*a;gb+=wt*d;weight+=wt
                step+=1;gw/=weight;gb/=weight
                mW=.9*mW+.1*gw;vW=.999*vW+.001*gw**2;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb**2
                rate=(.0012 if epoch<=25 else .00055)*np.sqrt(1-.999**step)/(1-.9**step)
                W-=rate*mW/(np.sqrt(vW)+1e-8);b-=rate*mb/(np.sqrt(vb)+1e-8)
        if epoch%10==0 or epoch==args.epochs:
            coef=coef_fit(train,W,b);result=score(v,W,b,coef)
            print(epoch,"valid",result,"elapsed_s",round(time.perf_counter()-start,1),flush=True)
            if result["all"]<best:
                best=result["all"];np.savez(save,center=center,scale=scale,W=W,b=b,coef=coef,epoch=epoch,validation=best)


if __name__=="__main__":main()
