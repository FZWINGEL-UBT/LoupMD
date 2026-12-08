"""Refit the force-selected model on labelled water, or rediscover the dictionary with two pursuit fits."""
from pathlib import Path
import argparse
import re
import numpy as np
from predict_water import WaterDictionary, labelled_frames, pair_and_bend


def scatter(matrix, indices, values, sign):
    if len(indices) == 0:
        return
    order = np.argsort(indices, kind="stable")
    ids = indices[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ids))+1]
    matrix[ids[starts]] += sign * np.add.reduceat(values[order], starts, axis=0)


def design(model, species, x, cell, kept, parents):
    """E columns and negative coordinate derivatives grouped by receiver species."""
    natoms = len(x)
    types = (species == "O").astype(int)
    i, j = np.triu_indices(natoms, 1)
    delta = x[j]-x[i]
    delta -= np.rint(delta @ np.linalg.inv(cell)) @ cell
    radius = np.linalg.norm(delta, axis=1)
    near = radius < max(4.4, model.radius)
    i, j, delta, radius = i[near], j[near], delta[near], radius[near]
    energy = np.zeros(44+len(kept))
    force = np.zeros((natoms, 3, 44+len(kept)), np.float32)
    for k, row in enumerate(np.eye(44)):
        energy[k], force[:, :, k], _ = pair_and_bend(types, i, j, delta, radius, row)
    i, j, _, unit, radial, dradial, layers, power = model.density(types, i, j, delta, radius)
    d = power.shape[1]
    npr = len(model.a)
    qa, qb = np.triu_indices(parents.shape[1])
    nq = len(qa)
    for t in (0,1):
        ids = np.flatnonzero(types == t)
        edges = np.flatnonzero(types[i] == t)
        scalar = np.flatnonzero((kept >= t*d) & (kept < (t+1)*d))
        prod = np.flatnonzero((kept >= 2*d+t*nq) & (kept < 2*d+(t+1)*nq))
        local = kept[scalar]-t*d
        q = kept[prod]-2*d-t*nq
        pa, pb = parents[t,qa[q]], parents[t,qb[q]]
        required, inv = np.unique(np.r_[local, pa, pb], return_inverse=True)
        li, ai, bi = np.split(inv, [len(local), len(local)+len(q)])
        energy[44+scalar] = power[ids][:,local].sum(axis=0)
        energy[44+prod] = (power[ids][:,pa] * power[ids][:,pb]).sum(axis=0)
        columns = np.r_[44+scalar,44+prod]
        dc = np.zeros((natoms,3,len(columns)), np.float32)
        for start in range(0,len(edges),384):
            e = edges[start:start+384]
            jac = np.zeros((len(e),3,len(required)), np.float32)
            for degree, (moment, y, dy) in enumerate(layers):
                target = np.flatnonzero(required//npr == degree)
                pair = required[target] % npr
                for a,b in ((model.a[pair],model.b[pair]),(model.b[pair],model.a[pair])):
                    for z in (0,1):
                        ix = np.flatnonzero(types[j[e]] == z)
                        idx = np.flatnonzero(a//model.nr == z)
                        if len(ix) == 0 or len(idx) == 0:
                            continue
                        sub = e[ix]
                        other = moment[i[sub,None],b[idx]]
                        mr = np.einsum("nkq,nq->nk",other,y[sub])
                        ma = np.einsum("nkq,nqc->nck",other,dy[sub])
                        channel = a[idx] % model.nr
                        grad = ((mr*dradial[sub][:,channel])[:,None,:]*unit[sub,:,None]
                                + ma*radial[sub][:,None,channel])
                        jac[np.ix_(ix,np.arange(3),target[idx])] += grad
            px = power[i[e]]
            grad = np.concatenate((jac[:,:,li], jac[:,:,ai]*px[:,None,pb]+jac[:,:,bi]*px[:,None,pa]),axis=2)
            scatter(dc,i[e],grad,1)
            scatter(dc,j[e],grad,-1)
        force[:,:,columns] = dc
    return energy, force.reshape(natoms*3,-1).astype(float)


def training_frames(file):
    frames = list(labelled_frames(file))
    regimes = [re.search(r" regime=(\S+)", f[0])[1] for f in frames]
    for name, count in (("target",32),("hot",16),("close",16)):
        pool = np.flatnonzero(np.array(regimes)==name)
        for k in pool[np.linspace(0,len(pool)-1,count,dtype=int)]:
            yield frames[k], name


def moments(template, file, kept, parents):
    size = 44+len(kept)
    gram, rhs = np.zeros((size,size)), np.zeros(size)
    mean_basis = np.zeros(size)
    energy_sum, offset_count = 0.0, 0
    for (header,species,x,cell,reference), regime in training_frames(file):
        energy,force = design(template,species,x,cell,kept,parents)
        w = 0.03 if regime=="close" else 1.0
        gram += w*(force.T@force)
        rhs += w*(reference.ravel()@force)
        if regime!="close":
            mean_basis += energy
            energy_sum += float(re.search(r" REF_energy=(\S+)",header)[1])
            offset_count += 1
    scale = np.sqrt(np.maximum(np.diag(gram),1e-14))
    matrix = gram/scale[:,None]/scale[None,:] + 1e-7*np.eye(size)
    return matrix,rhs/scale,scale,mean_basis/offset_count,energy_sum/offset_count


def pursue(matrix,rhs,count):
    """Orthogonal matching pursuit by the exact remaining force-error gain."""
    residual, projected = rhs.copy(), matrix.copy()
    selected, ordered = np.zeros(len(rhs), dtype=bool), []
    for step in range(44+count):
        if step < 44:
            k = step
        else:
            reduction = residual**2/np.maximum(np.diag(projected),1e-14)
            reduction[selected] = -1
            k = int(reduction.argmax())
            ordered.append(k-44)
        selected[k] = True
        column = projected[:,k].copy()
        ratio = column/max(column[k],1e-14)
        residual -= residual[k]*ratio
        projected -= column[:,None]*ratio[None,:]
    return np.array(ordered)


def main(args):
    with np.load(args.template) as raw:
        kept = raw["indices"].astype(int)
        parents = raw["parents"].astype(int)
    template = WaterDictionary(args.template)
    d = template.linear.shape[1]
    if args.discover:
        empty = np.empty((2,0),int)
        matrix,rhs,*_ = moments(template,args.train,np.arange(2*d),empty)
        order = pursue(matrix,rhs,192)
        parents = np.stack([order[order//d==t][:16]%d for t in (0,1)])
        nq = 16*17//2
        kept = np.arange(2*(d+nq))
    matrix,rhs,scale,mean_basis,mean_energy = moments(template,args.train,kept,parents)
    subset = np.sort(pursue(matrix,rhs,128)) if args.discover else np.arange(len(kept))
    cols = np.r_[np.arange(44),44+subset]
    co = np.linalg.solve(matrix[np.ix_(cols,cols)],rhs[cols])/scale[cols]
    bias = mean_energy-mean_basis[cols]@co
    np.savez(args.output,nr=template.nr,lmax=template.max_degree,rc=template.radius,base=co[:44],
             indices=kept[subset].astype("uint16"),co=co[44:],bias=bias,parents=parents.astype("uint16"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--template",type=Path,default=Path(__file__).with_name("water172.npz"))
    parser.add_argument("--discover",action="store_true",help="Rebuild the force-selected feature topology.")
    main(parser.parse_args())
