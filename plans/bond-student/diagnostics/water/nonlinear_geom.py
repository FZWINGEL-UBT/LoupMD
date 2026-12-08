"""Analytic first derivatives for the geometry of the standalone water student."""
import numpy as np
from itertools import combinations
from atomic import wrap


class Jet:
    """Scalar feature and batch of its local Cartesian derivatives."""
    __array_priority__=10
    def __init__(self,val,jac): self.v,self.j=val,jac
    def __add__(self,b):
        if isinstance(b,Jet):return Jet(self.v+b.v,self.j+b.j)
        return Jet(self.v+b,self.j)
    __radd__=__add__
    def __neg__(self):return Jet(-self.v,-self.j)
    def __sub__(self,b):return self+(-b)
    def __rsub__(self,b):return b+(-self)
    def __mul__(self,b):
        if isinstance(b,Jet):
            return Jet(self.v*b.v,self.j*b.v[:,None]+b.j*self.v[:,None])
        return Jet(self.v*b,self.j*(b[:,None] if isinstance(b,np.ndarray) else b))
    __rmul__=__mul__
    def __truediv__(self,b):return self*recip(b) if isinstance(b,Jet) else self*(1/b)


def recip(x):
    a=1/x.v
    return Jet(a,-a[:,None]**2*x.j)


def sqrt(x):
    s=np.sqrt(np.maximum(x.v,1e-20))
    return Jet(s,x.j*(.5/s)[:,None])


def gate(x,on,off):
    t=np.clip((x.v-on)/(off-on),0,1)
    value=1-t**3*(10+t*(-15+6*t))
    dg=-30*t*t*(1-t)**2/(off-on)
    return Jet(value,x.j*dg[:,None])


def dot(u,v):return sum(a*b for a,b in zip(u,v))
def minus(u,v):return [a-b for a,b in zip(u,v)]
def times(u,s):return [a*s for a in u]
def norm(u):return sqrt(dot(u,u))
def addv(u,v):return [a+b for a,b in zip(u,v)]


def variables(matrices):
    dim=len(matrices)*3
    arr=[]
    for k,data in enumerate(matrices):
        v=[]
        for a in range(3):
            j=np.zeros((len(data),dim))
            j[:,3*k+a]=1.
            v.append(Jet(data[:,a],j))
        arr.append(v)
    return arr


def design_geom(sp,pos,cell,mode,site=False):
    oo=np.flatnonzero(sp=="O");hh=np.flatnonzero(sp=="H");inv=np.linalg.inv(cell)
    dh=wrap(pos[hh][None,:,:]-pos[oo][:,None,:],cell,inv)
    io,ih=np.nonzero(np.linalg.norm(dh,axis=2)<1.48)
    num=np.bincount(io,minlength=len(oo))
    t=np.arange(len(io))-(np.cumsum(num)-num)[io]
    ns=max(1,num.max());arm=np.zeros((len(oo),ns,3));mask=np.zeros((len(oo),ns),bool)
    ids=np.zeros((len(oo),ns),int)
    arm[io,t]=dh[io,ih];mask[io,t]=True;ids[io,t]=hh[ih]
    i,j=np.triu_indices(len(oo),1)
    D=wrap(pos[oo[j]]-pos[oo[i]],cell,inv)
    keep=np.linalg.norm(D,axis=1)<4.4
    D=D[keep];i=i[keep];j=j[keep]
    slots=np.column_stack((oo[i],oo[j],ids[i],ids[j]))
    var=variables([D]+[arm[o,k] for o in (i,j) for k in range(ns)])
    d=var[0];r=norm(d);unit=times(d,recip(r));cut=gate(r,3.55,4.4)
    ends=[]
    for side,o in enumerate((i,j)):
        vs=var[1+side*ns:1+(side+1)*ns];m=mask[o];hs=[];rs=[];ws=[]
        for k,a in enumerate(vs):
            # Dummy slots carry zero weight and obtain a fixed finite length.
            L=sqrt(dot(a,a)+(~m[:,k]).astype(float))
            hs.append(times(a,recip(L)));rs.append(L);ws.append(gate(L,1.18,1.48)*m[:,k])
        bis=[sum(ws[k]*hs[k][c] for k in range(ns)) for c in range(3)]
        bis=times(bis,recip(sqrt(dot(bis,bis)+.05**2)))
        stretch=sum(ws[k]*(rs[k]-.97)*4 for k in range(ns))
        bend=sum(ws[k]*ws[l]*(dot(hs[k],hs[l])+.25)*3 for k,l in combinations(range(ns),2))
        if isinstance(bend,int):bend=0*r
        ends.append((vs,hs,ws,bis,stretch,bend))
    cum=[]
    projections=[]
    for side,(vs,hs,ws,bis,stretch,bend) in enumerate(ends):
        n=times(unit,-1 if side else 1);edge=times(d,-1 if side else 1)
        x=[dot(h,n if mode=="axis" else ends[1-side][3]) for h in hs]
        # A matched, bond-direction-blind partner-bisector descriptor in the control.
        close=[gate(norm(minus(edge,a)),1.75,3.05) for a in vs] if mode=="axis" else [((q+1)*.5)*((q+1)*.5)*((q+1)*.5) for q in x]
        u=sum(w*q*.5 for w,q in zip(ws,x));p=sum(w*q*q*.5 for w,q in zip(ws,x))
        hb=sum(w*a*.5 for w,a in zip(ws,close))
        hhdir=sum(w*a*q*.5 for w,a,q in zip(ws,close,x))
        cum.append((u,p,hb,hhdir,stretch,bend));projections.append(x)
    a,b=cum
    h=[r-3.1]+[a[c]+b[c] for c in range(6)]+[a[c]*b[c] for c in range(6)]
    h += [a[0]*b[1]+b[0]*a[1],a[0]*a[2]+b[0]*b[2],a[2]*a[4]+b[2]*b[4],
          a[2]*a[5]+b[2]*b[5],a[4]*b[5]+b[4]*a[5]]
    t1=t2=t3=0*r
    for k in range(ns):
        for l in range(ns):
            left,right=ends
            x,y=projections[0][k],projections[1][l];angle=dot(left[1][k],right[1][l])
            # For the control, the contractions remain pure arm-arm geometry.
            transverse=angle+x*y if mode=="axis" else angle
            w=left[2][k]*right[2][l]*.25
            t1=t1+w*angle
            t2=t2+w*(2*transverse*transverse-(1-x*x)*(1-y*y))
            t3=t3+w*x*y*transverse
    h+=[t1,t2,t3]
    values=np.stack([f.v for f in h],1)
    jac=np.stack([f.j for f in h],1)
    dimer=(values.astype('f'),jac.astype('f'),cut.v.astype('f'),cut.j.astype('f'),slots.astype('i'))
    if not site:return dimer
    fields=[]
    for own,other in ((a,b),(b,a)):
        one=1+0*r
        feat=[one,own[0],own[1],own[2],own[3],other[0],other[2],own[0]*other[0],own[2]*other[2],t1,t2,
              own[4]*own[2],own[5]*own[2]]
        spec=[]
        for mu,width in ((2.78,.30),(3.25,.36),(3.87,.42)):
            z=(r-mu)/width;gauss=np.exp(-.5*z.v*z.v)
            win=cut*Jet(gauss,(-z.v*gauss)[:,None]*z.j)
            spec.extend(win*f for f in feat)
        fields.append((np.stack([f.v for f in spec],1),np.stack([f.j for f in spec],1).astype('f')))
    s=np.zeros((len(oo),len(spec)))
    np.add.at(s,i,fields[0][0]);np.add.at(s,j,fields[1][0])
    if site=="gram":
        # Cross-axis O-O-O information. Each oxygen gets four weighted vector
        # and traceless-quadrupole densities. Two windows distinguish first and
        # second shell. The other weights use the central and partner arm scores.
        mux=[(2.82,.38),(3.62,.52)]
        windows=[]
        for mu,width in mux:
            z=(r-mu)/width;gauss=np.exp(-.5*z.v*z.v)
            windows.append(cut*Jet(gauss,(-z.v*gauss)[:,None]*z.j))
        directional=[]
        Q=[unit[x]*unit[y]-(1/3 if x==y else 0) for x,y in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        for side in range(2):
            scalars=[windows[0],windows[1],windows[0]*cum[side][2],windows[0]*cum[1-side][2]]
            vec=times(unit,-1 if side else 1)
            z=[[w*f for f in vec+Q] for w in scalars]
            vv=np.stack([np.stack([f.v for f in row],1) for row in z],1).astype('f')
            jj=np.stack([np.stack([f.j for f in row],1) for row in z],1).astype('f')
            directional.append((vv,jj))
        pooled=np.zeros((len(oo),4,9),dtype='f')
        np.add.at(pooled,i,directional[0][0]);np.add.at(pooled,j,directional[1][0])
        gr=[];gdl=[];gdr=[]
        for b0 in range(4):
            for b1 in range(b0,4):
                for lo,hi,metric in ((0,3,np.ones(3,'f')),(3,9,np.array([1,1,1,2,2,2],'f'))):
                    aa=pooled[:,b0,lo:hi]*metric;bb=pooled[:,b1,lo:hi]*metric
                    gr.append(np.sum(aa*pooled[:,b1,lo:hi],axis=1))
                    for ix,end,out in ((i,directional[0],gdl),(j,directional[1],gdr)):
                        ja=end[1][:,b0,lo:hi,:];jb=end[1][:,b1,lo:hi,:]
                        out.append(np.einsum("bc,bcd->bd",bb[ix],ja)+np.einsum("bc,bcd->bd",aa[ix],jb))
        s=np.column_stack((s,np.stack(gr,1)))
        fields=[(fields[0][0],np.concatenate((fields[0][1],np.stack(gdl,1)),axis=1)),
                (fields[1][0],np.concatenate((fields[1][1],np.stack(gdr,1)),axis=1))]
    return dimer,(s.astype('f'),fields[0][1],fields[1][1],i,j)


def scatter(part,slots,nat):
    """Local derivative w.r.t. OO, LH, RH vectors -> atom forces. Extra axes allowed."""
    ns=(slots.shape[1]-2)//2
    g=part.reshape((len(part),1+2*ns,3)+part.shape[2:])
    out=np.zeros((nat,3)+part.shape[2:],part.dtype)
    np.add.at(out,slots[:,0],g[:,0]+g[:,1:1+ns].sum(1))
    np.add.at(out,slots[:,1],-g[:,0]+g[:,1+ns:].sum(1))
    for k in range(2*ns):np.add.at(out,slots[:,2+k],-g[:,1+k])
    return out


def transpose(vec,slots):
    left,right=vec[slots[:,0]],vec[slots[:,1]]
    ns=(slots.shape[1]-2)//2
    return np.concatenate([left-right]+[left-vec[slots[:,2+k]] for k in range(ns)]
        +[right-vec[slots[:,2+ns+k]] for k in range(ns)],axis=1)


def backbone(sp,pos,cell):
    """Same 44 pair/stretch/bend energies as the linear control, analytic derivatives."""
    i,j=np.triu_indices(len(sp),1);inv=np.linalg.inv(cell)
    ds=wrap(pos[j]-pos[i],cell,inv);r0=np.linalg.norm(ds,axis=1)
    nat=len(sp);F=np.zeros((nat,3,44));E=np.zeros(44);cursor=0
    oi,oj=sp[i]=="O",sp[j]=="O"
    for pair,lo in ((oi&oj,2.1),(oi^oj,1.28),(~oi&~oj,1.15)):
        keep=pair&(r0<4.4);d=ds[keep];r=r0[keep]
        sw=gate(Jet(r,np.ones((len(r),1))),3.75,4.4)
        z=r[:,None]-np.linspace(lo,4.35,10);g=np.exp(-.5*(z/.25)**2)
        ft=g*(sw.j-sw.v[:,None]*z/.25**2)
        der=(d/r[:,None])[:,:,None]*ft[:,None,:]
        E[cursor:cursor+10]=(g*sw.v[:,None]).sum(0)
        np.add.at(F[:,:,cursor:cursor+10],i[keep],der);np.add.at(F[:,:,cursor:cursor+10],j[keep],-der)
        cursor+=10
    m=(oi^oj)&(r0<1.48)
    o=np.where(oi[m],i[m],j[m]);h=np.where(oi[m],j[m],i[m])
    d=wrap(pos[h]-pos[o],cell,inv);r=r0[m]
    ix=np.argsort(o,kind="stable");o,h,d,r=o[ix],h[ix],d[ix],r[ix]
    cut=gate(Jet(r,np.ones((len(r),1))),1.18,1.48)
    z=8*(r-.97);powers=np.arange(1,5)[None,:];v=z[:,None]**powers
    der=(d/r[:,None])[:,:,None]*(v*cut.j+cut.v[:,None]*8*powers*z[:,None]**(powers-1))[:,None,:]
    np.add.at(F[:,:,30:34],o,der);np.add.at(F[:,:,30:34],h,-der);E[30:34]=(cut.v[:,None]*v).sum(0)
    cnt=np.bincount(o,minlength=nat);starts=np.cumsum(cnt)-cnt
    for t,u in combinations(range(cnt.max()),2):
        centers=np.flatnonzero(cnt>u);a=starts[centers]+t;b=starts[centers]+u
        x,y=variables([d[a],d[b]]);na,nb=norm(x),norm(y);w=gate(na,1.18,1.48)*gate(nb,1.18,1.48)
        c=3*(dot(x,y)/(na*nb)+.25);s=8*(na-.97);q=8*(nb-.97)
        terms=[c,c*c,c*c*c,c*c*c*c,c*(s+q),c*c*(s+q),c*(s*s+q*q),c*s*q,s*q,s*s*q*q]
        terms=[w*v for v in terms];gd=np.stack([v.j for v in terms],axis=-1);E[34:]+=np.stack([v.v for v in terms],1).sum(0)
        np.add.at(F[:,:,34:],centers,gd[:,:3]+gd[:,3:])
        np.add.at(F[:,:,34:],h[a],-gd[:,:3]);np.add.at(F[:,:,34:],h[b],-gd[:,3:])
    return E,F.reshape(-1,44).astype('f')
