"""Conservative linear-force diagnostic for connected Ti--Sr--O motifs. Uses only NumPy."""
import argparse
import json
import os
import re
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

SPECIES = {"O": 0, "Ti": 1, "Sr": 2}
NODES = 12
NPAIR = 6 * NODES
NFEATURE = NPAIR + 6 + 8 + 8
RC = 1.30 + (NODES + 1) * 0.34


def frames(path, stride):
    with path.open() as stream:
        for index, line in enumerate(iter(lambda: stream.readline(), "")):
            count = int(line)
            metadata = stream.readline()
            lines = [stream.readline() for _ in range(count)]
            if index % stride:
                continue
            cell = np.fromstring(re.search('Lattice="([^"]+)', metadata)[1], sep=" ").reshape(3, 3)
            properties = re.search(r"Properties=(\S+)", metadata)[1].split(":")
            fields = {}
            offset = 0
            for name, _, size in zip(properties[::3], properties[1::3], properties[2::3]):
                fields[name] = offset
                offset += int(size)
            tokens = [row.split() for row in lines]
            species = np.array([SPECIES[row[fields["species"]]] for row in tokens])
            def vector(name):
                start = fields[name]
                return np.array([row[start:start+3] for row in tokens], dtype=float)
            trajectory = re.search(r"trajectory_id=(\S+)",metadata)
            yield species, vector("pos"), cell, vector("REF_forces"), trajectory[1] if trajectory else "unspecified"


class Scalar:
    """Value and exact derivative w.r.t. six scalar products, batched over motifs."""
    __array_priority__ = 100
    def __init__(self, value, grad):
        self.v, self.g = value, grad
    def __add__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.v + other.v, self.g + other.g)
        return Scalar(self.v + other, self.g)
    __radd__ = __add__
    def __neg__(self):
        return Scalar(-self.v, -self.g)
    def __sub__(self, other):
        return self + (-other)
    def __rsub__(self, other):
        return (-self) + other
    def __mul__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.v * other.v, self.g * other.v[:, None] + other.g * self.v[:, None])
        return Scalar(self.v * other, self.g * other)
    __rmul__ = __mul__
    def __pow__(self, power):
        return Scalar(self.v**power, self.g * (power * self.v**(power-1))[:, None])


def switch(squared_distance, inner, outer):
    """C2 switch polynomial in squared distance, with exact zero past outer."""
    x = (squared_distance.v-inner**2) / (outer**2-inner**2)
    t = np.clip(x, 0, 1)
    v = (1-t)**3 * (1+3*t+6*t*t)
    dv = -30*t*t*(1-t)**2 / (outer**2-inner**2)
    return Scalar(v, squared_distance.g * dv[:, None])


def motifs(D, energies, col, center, end, atom_x, atom_y, displacements, double):
    b = displacements[center, end]
    x = displacements[center, atom_x]
    y = displacements[center, atom_y]
    dot = lambda a,c: np.einsum("ij,ij->i", a,c)
    values = (dot(b,b), dot(x,x), dot(y,y), dot(b,x), dot(b,y), dot(x,y))
    B,X,Y,P,Q,W = [Scalar(v, np.broadcast_to(np.eye(6)[j], (len(v),6))) for j,v in enumerate(values)]
    envelope = switch(B,3.8,4.2) * switch(X,2.24,2.65) * switch(B+X-2*P,2.96,3.4)
    r = (B - 3.38**2) * 0.5
    axial = (P*B**(-0.5)-1.127) * 2.0
    transverse = (X-P*P*B**(-1)-2.54) * 0.7
    if double:
        envelope = envelope * switch(Y,2.24,2.65) * switch(B+Y-2*Q,2.96,3.4)
        az = (W-P*Q*B**(-1)) * (1/2.54)
        az2 = 2*az*az - (X-P*P*B**(-1))*(Y-Q*Q*B**(-1))*(1/2.54**2)
        av_ax = (axial + (Q*B**(-0.5)-1.127)*2.0) * 0.5
        av_tr = (transverse + (Y-Q*Q*B**(-1)-2.54)*0.7) * 0.5
        basis = [a*v for a in (az,az2) for v in (1, r, av_ax, av_tr)]
    else:
        basis = [1, axial, transverse, axial**2, transverse**2, axial*transverse,
                 axial**3, transverse**3, axial**2*transverse, axial*transverse**2,
                 r*axial, r*transverse, r*axial**2, r*transverse**2]
    for k, v in enumerate(basis, col):
        e = envelope * v
        energies[k] = np.sum(e.v)
        g = e.g.T
        gb = 2*b*g[0,:,None] + x*g[3,:,None] + y*g[4,:,None]
        gx = 2*x*g[1,:,None] + b*g[3,:,None] + y*g[5,:,None]
        gy = 2*y*g[2,:,None] + b*g[4,:,None] + x*g[5,:,None]
        np.add.at(D[:,:,k], center, gb+gx+gy)
        np.add.at(D[:,:,k], end, -gb)
        np.add.at(D[:,:,k], atom_x, -gx)
        if double:
            np.add.at(D[:,:,k], atom_y, -gy)


def features(species, pos, cell):
    n = len(pos)
    diff = pos[None,:,:] - pos[:,None,:]
    frac = diff @ np.linalg.inv(cell)
    diff -= np.rint(frac) @ cell
    distance2 = np.einsum("ijk,ijk->ij",diff,diff)
    # All actual motif bonds are far inside half the shortest cell height.
    i,j = np.nonzero(np.triu(distance2 < RC**2,1))
    distance = np.sqrt(distance2[i,j])
    dvec = diff[i,j] / distance[:,None]
    s1 = np.minimum(species[i],species[j])
    s2 = np.maximum(species[i],species[j])
    group = s2*(s2+1)//2+s1
    D = np.zeros((n,3,NFEATURE))
    energies = np.zeros(NFEATURE)
    for offset in range(-1,3):
        raw = (distance-1.30)/0.34
        node = np.floor(raw).astype(int) + offset
        active = (node >= 0) & (node < NODES)
        c = node[active]+NODES*group[active]
        t = raw[active]-node[active]
        a = np.abs(t)
        v = np.where(a<1, (4-6*a*a+3*a**3)/6, (2-a)**3/6)
        dv = np.where(a<1, -2*a+1.5*a*a, -0.5*(2-a)**2)*np.sign(t)/0.34
        energies[:NPAIR] += np.bincount(c, weights=v,minlength=NPAIR)
        for axis in range(3):
            f = dv*dvec[active,axis]
            D[:,axis,:NPAIR] += (np.bincount(i[active]*NPAIR+c,weights=f,minlength=n*NPAIR)
                                 -np.bincount(j[active]*NPAIR+c,weights=f,minlength=n*NPAIR)).reshape(n,NPAIR)
    ti,sr = np.nonzero((species[:,None]==1) & (species[None,:]==2) & (distance2<4.2**2))
    oxy = np.flatnonzero(species==0)
    shared = ((distance2[ti[:,None],oxy[None,:]] < 2.65**2) &
              (distance2[sr[:,None],oxy[None,:]] < 3.4**2))
    b, slot = np.nonzero(shared)
    ox = oxy[slot]
    motifs(D, energies, NPAIR, ti[b], sr[b], ox, ti[b], diff, False)
    counts = np.sum(shared, axis=1)
    width = np.max(counts, initial=0)
    slots = np.zeros((len(ti),width),int)
    slots[b,np.arange(len(b))-np.repeat(np.cumsum(counts)-counts,counts)] = ox
    a,c = np.triu_indices(width,1)
    bb,p = np.nonzero(counts[:,None] > c[None,:])
    motifs(D, energies, NPAIR+14, ti[bb], sr[bb], slots[bb,a[p]], slots[bb,c[p]], diff, True)
    return energies, D.reshape(-1,NFEATURE), (len(ti),len(ox),len(bb))


def dataset(path, stride, finite_diff=False):
    stats=[]
    counts=[]
    fd_max=None
    for frame,(sp,pos,cell,F,tid) in enumerate(frames(path,stride)):
        energy, A, counts_i = features(sp,pos,cell)
        counts.append(counts_i)
        if finite_diff and frame==0:
            direction=np.random.default_rng(42).normal(size=pos.shape)
            direction/=np.linalg.norm(direction)
            h=2e-5
            plus=features(sp,pos+h*direction,cell)[0]
            minus=features(sp,pos-h*direction,cell)[0]
            numeric=(plus-minus)/(2*h)
            analytic=-(direction.ravel()@A)
            fd_max=float(np.max(np.abs(numeric-analytic)))
            print("max column directional gradient absolute error",fd_max,flush=True)
            assert np.allclose(numeric,analytic,rtol=1e-4,atol=2e-7)
            assert np.max(np.abs(A.reshape(len(sp),3,-1).sum(axis=0)))<1e-8
        y=F.ravel()
        stats.append((A.T@A,A.T@y,float(y@y),len(y),tid))
    print(path.name,"frames",len(stats),"mean bonds/one/two per frame",np.mean(counts,axis=0),flush=True)
    metadata={"file":path.name,"frame_count":len(stats),"force_components":sum(row[3] for row in stats),
              "mean_axes_one_witness_two_witnesses":np.mean(counts,axis=0).tolist(),
              "max_directional_fd_discrepancy":fd_max}
    return stats,metadata


def scores(training, evaluation):
    gram=sum(row[0] for row in training)
    rhs=sum(row[1] for row in training)
    study={"pairs":list(range(NPAIR)),
           "pairs+one6":list(range(NPAIR+6)),
           "pairs+one14":list(range(NPAIR+14)),
           "pairs+one6+azimuth8":list(range(NPAIR+6))+list(range(NPAIR+14,NFEATURE)),
           "pairs+one14+azimuth8":list(range(NFEATURE))}
    result={}
    for label,idx in study.items():
        scale=np.sqrt(np.maximum(gram.diagonal()[idx],1e-14))
        normal=gram[np.ix_(idx,idx)]/(scale[:,None]*scale[None,:])
        weights=np.linalg.solve(normal+1e-7*np.eye(len(idx)),rhs[idx]/scale)/scale
        def loss(data):
            squared=np.array([max(0, yy - 2*weights@xy[idx]+weights@xx[np.ix_(idx,idx)]@weights) for xx,xy,yy,num,tid in data])
            n=np.array([row[3] for row in data])
            return 1000*np.sqrt(squared.sum()/n.sum())
        result[label]={"columns":len(idx),"train_meV_A":loss(training),"valid_meV_A":loss(evaluation),
                       "valid_by_trajectory":{tid:loss([row for row in evaluation if row[4]==tid]) for tid in sorted({row[4] for row in evaluation})}}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=(Path(__file__).resolve().parents[4] / ".tmp_o")/"ws_hub/data/sto")
    parser.add_argument("--train-stride",type=int,default=1)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    train,train_meta=dataset(args.data/"train.xyz",args.train_stride,True)
    valid,valid_meta=dataset(args.data/"valid.xyz",1)
    results=scores(train,valid)
    results["metadata"]={"training": train_meta,"validation":valid_meta,"force_component_units":"meV/Angstrom",
                         "scaled_normal_ridge":1e-7,"fit_targets":"teacher force components only"}
    output=json.dumps(results,indent=2)
    print(output,flush=True)
    if args.out:
        args.out.write_text(output+"\n")
