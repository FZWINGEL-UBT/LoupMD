"""Fit conservative linear energy features to atomic teacher forces. CPU only.

Run python plans/bond-student/diagnostics/water/atomic.py from checkout. No test-set access.
"""
import sys
import re
from itertools import combinations
from fit import np, SRC, scan

RAD = np.linspace(2.40, 4.15, 5)
RC = 4.4
EPS = 1e-5


def switch(r, on, off):
    t = np.clip((r-on)/(off-on), 0.0, 1.0)
    return 1-t**3*(10+t*(-15+6*t))


def wrap(d, cell, inv):
    return d-np.rint(d@inv)@cell


def load(file, offset):
    file.seek(offset)
    n = int(file.readline())
    head = file.readline().decode()
    cell = np.fromstring(re.search(r'Lattice="([^"]+)',head)[1],sep=" ").reshape(3,3)
    props = re.search(r"Properties=([^ ]+)",head)[1].split(":")
    offsets = {}
    k=0
    for prop,w in zip(props[::3],props[2::3]):
        offsets[prop]=k
        k+=int(w)
    data=[file.readline().decode().split() for _ in range(n)]
    species=np.array([r[0] for r in data])
    vals=np.array([r[1:] for r in data],float)
    s=offsets["REF_forces"]-1
    return species,vals[:,:3],cell,vals[:,s:s+3],vals[:,offsets["mol_id"]-1].astype(int),re.search(r" frame_id=([^ ]+)",head)[1]


def radial(r, centers, width, ron, rc):
    gaussian=np.exp(-0.5*((r[:,None]-centers[None,:])/width)**2)
    return gaussian*switch(r,ron,rc)[:,None]


def angle_energy(a,b):
    l=np.linalg.norm(a,axis=1)
    r=np.linalg.norm(b,axis=1)
    c=((a*b).sum(1)/(l*r)+0.25)*3
    u=(l-.97)*8
    v=(r-.97)*8
    powers=[c,c*c,c**3,c**4,c*(u+v),c*c*(u+v),c*(u*u+v*v),c*u*v,u*v,u*u*v*v]
    return (switch(l,1.18,1.48)*switch(r,1.18,1.48))[:,None]*np.column_stack(powers)


def angles_and_contacts(d,la,ra,lmask,rmask):
    r=np.linalg.norm(d,axis=1)
    n=d/r[:,None]
    ll=np.linalg.norm(la,axis=2)
    rl=np.linalg.norm(ra,axis=2)
    lu=la/np.where(lmask,ll,1)[:,:,None]
    ru=ra/np.where(rmask,rl,1)[:,:,None]
    lw=switch(ll,1.18,1.48)*lmask
    rw=switch(rl,1.18,1.48)*rmask
    lb=np.einsum("bw,bwc->bc",lw,lu)
    rb=np.einsum("bw,bwc->bc",rw,ru)
    # Smooth control normalization even if an oxygen has no covalent arms.
    lb/=np.sqrt((lb*lb).sum(1)+0.05**2)[:,None]
    rb/=np.sqrt((rb*rb).sum(1)+0.05**2)[:,None]
    laxis=np.einsum("bwc,bc->bw",lu,n)
    raxis=-np.einsum("bwc,bc->bw",ru,n)
    ldist=np.linalg.norm(d[:,None,:]-la,axis=2)
    rdist=np.linalg.norm(d[:,None,:]+ra,axis=2)
    ld=switch(ldist,1.75,3.05)
    rd=switch(rdist,1.75,3.05)
    parts=[]
    for x,y,g,h in ((np.einsum("bwc,bc->bw",lu,rb),np.einsum("bwc,bc->bw",ru,lb),lw,rw),
                      (laxis,raxis,lw,rw),(laxis,raxis,lw*ld,rw*rd)):
        u=(x*g).sum(1)/2
        v=(y*h).sum(1)/2
        p=(x*x*g).sum(1)/2
        q=(y*y*h).sum(1)/2
        parts.append(np.column_stack((u+v,p+q,u*v,p*q,u*q+v*p)))
    angular=np.column_stack(parts)
    # One directed contact for each donor O-H and partner O, clustered by
    # (donor O,H). Smooth gates allow any number of covalent arms and acceptors.
    win=switch(r,3.5,RC)[:,None]
    ql=np.stack((lw*ld*((1+laxis)/2)**2*win,lw*switch(r,2.70,3.55)[:,None],lw*ld*win),axis=-1)
    qr=np.stack((rw*rd*((1+raxis)/2)**2*win,rw*switch(r,2.70,3.55)[:,None],rw*rd*win),axis=-1)
    # One stretch and one bend displacement per covalent arm. In the case
    # of >2 arms each neighbor entering a bend is weighted continuously.
    def distort(length,unit,weight):
        dots=np.einsum("buc,bvc->buv",unit,unit)
        couplings=3*(dots+0.25)*(1-np.eye(length.shape[1]))[None,:,:]
        angle=np.einsum("buv,bv->bu",couplings,weight)
        return np.stack((8*(length-.97),angle),axis=-1)
    return angular,ql,qr,distort(ll,lu,lw),distort(rl,ru,rw)


def build(species,pos,cell,ids, with_grad=True):
    nat=len(pos)
    inv=np.linalg.inv(cell)
    oo=np.flatnonzero(species=="O")
    hh=np.flatnonzero(species=="H")
    ia,ja=np.triu_indices(nat,1)
    dv=wrap(pos[ja]-pos[ia],cell,inv)
    dist=np.linalg.norm(dv,axis=1)
    is_oi=species[ia]=="O"
    is_oj=species[ja]=="O"
    d_oh=wrap(pos[hh][None,:,:]-pos[oo][:,None,:],cell,inv)
    rd_oh=np.linalg.norm(d_oh,axis=2)
    io,ih=np.nonzero(rd_oh<1.48)
    narm=np.bincount(io,minlength=len(oo))
    start=np.cumsum(narm)-narm
    slot=np.arange(len(io))-start[io]
    nslot=narm.max()
    arm=np.zeros((len(oo),nslot,3))
    mask=np.zeros((len(oo),nslot),bool)
    hid=np.zeros((len(oo),nslot),int)
    arm[io,slot]=d_oh[io,ih]
    mask[io,slot]=True
    hid[io,slot]=hh[ih]
    audit=(len(io),np.count_nonzero(ids[oo[io]]!=ids[hh[ih]]),
           np.count_nonzero(np.bincount(ih,minlength=len(hh))!=1),
           sum(ids[oi] in ids[hh] and n!=2 for oi,n in zip(oo,narm)),int(nslot))
    nx=3*10+4+10+len(RAD)*15+2+12
    design=np.zeros((nat,3,nx))
    energies=np.zeros(nx)
    k=0
    # A shared geometric pair + covalent stretch + H-O-H backbone.
    for types,lo in ((is_oi&is_oj,2.1),(is_oi^is_oj,1.28),(~is_oi&~is_oj,1.15)):
        keep=types&(dist<RC)
        i,j,r=ia[keep],ja[keep],dist[keep]
        centers=np.linspace(lo,4.35,10)
        f=lambda t: radial(t,centers,0.25,3.75,RC)
        energies[k:k+10]=f(r).sum(0)
        if with_grad:
            dr=(f(r+EPS)-f(r-EPS))/(2*EPS)
            grad=dv[keep,:,None]/r[:,None,None]*dr[:,None,:]
            np.add.at(design[:,:,k:k+10],i,grad)
            np.add.at(design[:,:,k:k+10],j,-grad)
        k+=10
    l,r=np.linalg.norm(arm[io,slot],axis=1),arm[io,slot]
    stretch=lambda t: switch(t,1.18,1.48)[:,None]*(((t-.97)*8)[:,None]**np.arange(1,5)[None,:])
    energies[k:k+4]=stretch(l).sum(0)
    if with_grad:
        dr=(stretch(l+EPS)-stretch(l-EPS))/(2*EPS)
        g=r[:,:,None]/l[:,None,None]*dr[:,None,:]
        np.add.at(design[:,:,k:k+4],oo[io],g)
        np.add.at(design[:,:,k:k+4],hh[ih],-g)
    k+=4
    eye=np.eye(3)*EPS
    for a,b in combinations(range(nslot),2):
        centers=np.flatnonzero(mask[:,a]&mask[:,b])
        arms=[arm[centers,a],arm[centers,b]]
        energies[k:k+10]+=angle_energy(*arms).sum(0)
        if with_grad:
            for hslot,t in enumerate((a,b)):
                for c in range(3):
                    plus=arms.copy(); plus[hslot]=arms[hslot]+eye[c]
                    minus=arms.copy(); minus[hslot]=arms[hslot]-eye[c]
                    g=(angle_energy(*plus)-angle_energy(*minus))/(2*EPS)
                    np.add.at(design[:,c,k:k+10],oo[centers],g)
                    np.add.at(design[:,c,k:k+10],hid[centers,t],-g)
    k+=10
    a,b=np.triu_indices(len(oo),1)
    d=wrap(pos[oo[b]]-pos[oo[a]],cell,inv)
    keep=np.linalg.norm(d,axis=1)<RC
    a,b,d=a[keep],b[keep],d[keep]
    arms=[d,arm[a].copy(),arm[b].copy()]
    lm,rm=mask[a],mask[b]
    def values(local):
        h,ql,qr,fl,fr=angles_and_contacts(*local,lm,rm)
        r=np.linalg.norm(local[0],axis=1)
        rad=radial(r,RAD,.38,3.75,RC)
        return (rad[:,:,None]*h[:,None,:]).reshape(len(r),-1),ql,qr,fl,fr
    basis,ql,qr,fl,fr=values(arms)
    energies[k:k+basis.shape[1]]=basis.sum(0)
    occ=np.zeros(mask.shape+(3,),dtype=float)
    np.add.at(occ,a,ql)
    np.add.at(occ,b,qr)
    # Competing acceptors on same donor arm, sum_{j<k} q_j*q_k;
    # companion saturation feature, E=sum_h occ^3.
    energies[-14]=(np.sum(occ[:,:,0]**2)-np.sum(ql[:,:,0]**2)-np.sum(qr[:,:,0]**2))/2
    energies[-13]=np.sum(occ[:,:,0]**3)
    mix=lambda f,q: np.einsum("bwf,bwq->bqf",f,q)
    # Each distortion times D or D^2: 3 fields x 2 powers x 2 distortions.
    e1=mix(fl,ql)+mix(fr,qr)
    e2=mix(fl,ql*occ[a])+mix(fr,qr*occ[b])
    energies[-12:]=np.stack((e1,e2),axis=2).sum(0).ravel()
    if not with_grad:
        return energies
    for role,ent in [(0,None)]+[(s,t) for s in (1,2) for t in range(nslot)]:
        if role and not np.any((lm if role==1 else rm)[:,ent]):
            continue
        for c in range(3):
            var=arms[role][:,c] if role==0 else arms[role][:,ent,c]
            saved=var.copy()
            var[:]=saved+EPS
            bp,lp,rp,flp,frp=values(arms)
            var[:]=saved-EPS
            bm,ln,rn,fln,frn=values(arms)
            var[:]=saved
            dg=(bp-bm)/(2*EPS)
            lq=(lp-ln)/(2*EPS)
            rq=(rp-rn)/(2*EPS)
            g1=((occ[a]-ql)*lq+(occ[b]-qr)*rq)[:,:,0].sum(1)
            g2=(3*occ[a]**2*lq+3*occ[b]**2*rq)[:,:,0].sum(1)
            lf=(flp-fln)/(2*EPS)
            rf=(frp-frn)/(2*EPS)
            x1=mix(lf,ql)+mix(fl,lq)+mix(rf,qr)+mix(fr,rq)
            x2=mix(lf,ql*occ[a])+2*mix(fl,lq*occ[a])+mix(rf,qr*occ[b])+2*mix(fr,rq*occ[b])
            g=np.column_stack((dg,g1,g2,np.stack((x1,x2),axis=2).reshape(len(a),12)))
            if role==0:
                np.add.at(design[:,c,k:],oo[a],g)
                np.add.at(design[:,c,k:],oo[b],-g)
            else:
                oidx=a if role==1 else b
                valid=mask[oidx,ent]
                np.add.at(design[:,c,k:],oo[oidx[valid]],g[valid])
                np.add.at(design[:,c,k:],hid[oidx[valid],ent],-g[valid])
    return design.reshape(nat*3,-1),audit


def run():
    base=44
    ix=np.arange(base,base+len(RAD)*15).reshape(len(RAD),15)
    ix0=np.arange(base)
    models={"base":ix0,"control":np.r_[ix0,ix[:,:5].ravel()],"axis":np.r_[ix0,ix[:,5:10].ravel()],
            "distal":np.r_[ix0,ix[:,10:].ravel()],"axis+distal":np.r_[ix0,ix[:,5:].ravel()],
            "axis+distal+coop":np.r_[ix0,ix[:,5:].ravel(),base+len(RAD)*15:base+len(RAD)*15+2]}
    start=base+len(RAD)*15+2
    for i,tag in enumerate(("donor","radial","distal")):
        ix2=np.arange(start+4*i,start+4*i+4)
        for n in (2,4):
            models[f"axis+distal+{tag}shift{n}"]=np.r_[models["axis+distal"],ix2[:n]]
    print("coefficients", {m:len(s) for m,s in models.items()},flush=True)
    fitted={}
    train_ids=set()
    for split,name in (("train","train_aug.xyz"),("valid","valid.xyz")):
        path=SRC/name
        frames=scan(path)
        if split=="train":
            chosen=[]
            for reg,n in (("target",24),("hot",12),("close",12)):
                pool=[item for item in frames if item[1]==reg]
                chosen.extend(pool[t] for t in np.linspace(0,len(pool)-1,n,dtype=int))
        else:
            chosen=frames
        grams={}
        rhs={}
        score={}
        audit=np.zeros(5,int)
        for m,s in models.items():
            grams[m]=np.zeros((len(s),len(s)))
            rhs[m]=np.zeros(len(s))
        with path.open("rb") as file:
            for it,(off,reg) in enumerate(chosen):
                sp,x,cell,f,ids,fid=load(file,off)
                if split=="train":
                    train_ids.add(fid)
                else:
                    assert fid not in train_ids
                des,a=build(sp,x,cell,ids)
                audit[:4]+=a[:4]
                audit[4]=max(audit[4],a[4])
                if it==0 and split=="train":
                    for ix_atom in (0,1):
                        xp=x.copy(); xm=x.copy()
                        xp[ix_atom,0]+=4e-5; xm[ix_atom,0]-=4e-5
                        fd=(build(sp,xm,cell,ids,False)-build(sp,xp,cell,ids,False))/(8e-5)
                        error=np.max(np.abs(fd-des[ix_atom*3]))
                        print("whole-frame FD max abs:",ix_atom,error,flush=True)
                        assert error<1e-5
                y=f.ravel()
                for m,sel in models.items():
                    inp=des[:,sel]
                    if split=="train":
                        grams[m]+=inp.T@inp
                        rhs[m]+=inp.T@y
                    else:
                        res=(inp@fitted[m]-y).reshape(-1,3)
                        val=score.setdefault((m,reg),np.zeros(6))
                        for k,mask in enumerate((np.ones(len(sp),bool),sp=="O",sp=="H")):
                            val[k*2]+=res[mask].size
                            val[k*2+1]+=np.sum(res[mask]**2)
                if (it+1)%12==0:
                    print(split,it+1,"frames",flush=True)
        print(split,"arm audit (all pairs, foreign ids, H degree!=1, O degree!=2, max O degree)",audit,flush=True)
        if split=="train":
            for m,gram in grams.items():
                scale=np.sqrt(np.maximum(np.diag(gram),1e-20))
                fitted[m]=np.linalg.solve(gram/scale[:,None]/scale[None,:]+1e-6*np.eye(len(scale)),rhs[m]/scale)/scale
        else:
            for m in models:
                for reg in ("all","target","hot"):
                    v=sum(val for (model,tag),val in score.items() if model==m and (tag==reg or reg=="all"))
                    err=1000*np.sqrt(v[1::2]/v[::2])
                    print(m,reg,"atom/O/H components RMSE meV/A"," ".join(f"{e:.2f}" for e in err))


if __name__=="__main__":
    run()
