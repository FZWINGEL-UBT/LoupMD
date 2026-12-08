"""Conservative, fixed-topology liquid-water student using five density probes.

Run fit_probe.py to fit the energy or use predict() with its saved coefficients.
Coordinates and cell rows are in angstrom, returned energy and forces in eV and eV/angstrom.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix


RADII = np.array([[2.65, 3.55, 4.65], [1.95, 2.85, 4.20]])  # source O, H
CENTER, DONOR, BACK, NORMAL = 0, 1.15, -.38, .68
WIDTH = 33


def wrapped(v, cell, inv):
    return v - np.rint(v @ inv) @ cell


def features(x, species, molecules, cell, oriented=True):
    """Return local scalar fields and the sparse derivative with respect to the input atoms."""
    inv = np.linalg.inv(cell)
    if np.min(1 / np.linalg.norm(inv, axis=0)) <= 2 * RADII.max():
        raise ValueError("The periodic cell is too narrow for minimum-image evaluation.")
    order = np.lexsort((species == "H", molecules)).reshape(-1, 3)
    if not (np.all(molecules[order] == molecules[order[:, :1]]) and
            np.all(species[order] == np.array(["O", "H", "H"])) and
            len(np.unique(molecules)) == len(order)):
        raise ValueError("A fixed topology of one oxygen and two hydrogens per molecule is required.")
    oxy, h1, h2 = order.T
    a = wrapped(x[h1] - x[oxy], cell, inv)
    b = wrapped(x[h2] - x[oxy], cell, inv)
    m = len(oxy)
    idx = np.arange(m)
    norm = np.cross(a, b)
    raw = np.zeros((m, WIDTH))
    row, col, val = [], [], []

    def add(owner, channel, atom, grad):
        axes = np.arange(3)
        row.append(np.broadcast_to((owner * WIDTH + channel)[:, None], grad.shape).ravel())
        col.append((3 * atom[:, None] + axes).ravel())
        val.append(grad.ravel())

    # Local covalent geometry. Squared distances and a dot product give polynomial derivatives.
    for k, (v, da, db) in enumerate(((np.sum(a*a,axis=1), 2*a, 0*b),
                                      (np.sum(b*b,axis=1), 0*a, 2*b),
                                      (np.sum(a*b,axis=1), b, a))):
        raw[:, k] = 4 * (v - (.94 if k < 2 else -.24))
        add(idx, k, h1, 4*da)
        add(idx, k, h2, 4*db)
        add(idx, k, oxy, -4*(da+db))

    # Restrict candidate atoms by a conservative triangle bound before evaluating each probe.
    dx = wrapped(x[None, :, :] - x[oxy, None, :], cell, inv)
    sites = [(0., 0., 0.), (DONOR, 0., 0.), (0., DONOR, 0.),
             (BACK, BACK, NORMAL), (BACK, BACK, -NORMAL)]
    if not oriented:
        sites = [(0., 0., 0.)] * 5
    offsets = [l*a + r*b + n*norm for l,r,n in sites]
    bound = RADII.max() + max(np.linalg.norm(d, axis=1).max() for d in offsets)
    if np.min(1 / np.linalg.norm(inv, axis=0)) <= 2*bound:
        # A probe can see a different periodic image from its oxygen.
        bounded = np.ones(dx.shape[:2], dtype=bool)
    else:
        bounded = np.einsum("ijk,ijk->ij", dx, dx) < bound**2
    owner, atom = np.nonzero(bounded & (molecules[oxy,None] != molecules[None,:]))
    rel = dx[owner,atom]
    hydrogen = species[atom] == "H"
    for s, ((l,r,n), offset) in enumerate(zip(sites,offsets)):
        dr = wrapped(rel-offset[owner], cell, inv)
        rr = np.einsum("ij,ij->i",dr,dr)
        for z, kind in enumerate((~hydrogen,hydrogen)):
            for k, rc in enumerate(RADII[z]):
                mask = kind & (rr < rc*rc)
                mo, at = owner[mask], atom[mask]
                u = 1 - rr[mask]/(rc*rc)
                ch = 3 + s*6 + z*3+k
                raw[:,ch] = np.bincount(mo, u**3, minlength=m)
                # Derivative on external nucleus and on the virtual probe.
                grad = (-6*u*u/(rc*rc))[:,None] * dr[mask]
                add(mo,ch,at,grad)
                gp = -np.column_stack([np.bincount(mo, grad[:,j], minlength=m) for j in range(3)])
                ga = l*gp + n*np.cross(b,gp)
                gb = r*gp + n*np.cross(gp,a)
                add(idx,ch,h1,ga)
                add(idx,ch,h2,gb)
                add(idx,ch,oxy,gp-ga-gb)
    jac = coo_matrix((np.concatenate(val),(np.concatenate(row),np.concatenate(col))),
                     shape=(m*WIDTH,3*len(x))).tocsr()
    jac.eliminate_zeros()
    return raw,jac


@lru_cache(maxsize=1)
def symmetry_basis():
    # Columns 0:20 are even. 20:27 change sign on exchanging the donor arms;
    # 27:33 change sign on exchanging the two below/above-plane probes.
    eye = np.eye(WIDTH)
    o, d1, d2, l1, l2 = [eye[k:k+6] for k in range(3,WIDTH,6)]
    return np.vstack([.5*(eye[0]+eye[1]),eye[2],o,.5*(d1+d2),.5*(l1+l2),
                      .5*(eye[0]-eye[1]),.5*(d1-d2),.5*(l1-l2)]).T


@lru_cache(maxsize=2)
def monomials(model):
    even = range(20)
    terms = [(i,) for i in even]
    for group in (even,range(20,27),range(27,33)):
        terms += list(itertools.combinations_with_replacement(group,2))
    # Flexible monomer through sixth degree. Quartic and higher terms vanish at reference geometry.
    for deg in range(3,7):
        terms += [s for s in itertools.combinations_with_replacement((0,1,20),deg) if s.count(20)%2 == 0]
    if model == "coupled":
        # Stretch/bend modulate each density pair at a given probe family.
        for u in (0,1):
            for group in (range(2,8),range(8,14),range(14,20),range(21,27),range(27,33)):
                terms += [(u,i,j) for i,j in itertools.combinations_with_replacement(group,2)]
    return terms


def design(x, species, molecules, cell, model="coupled", oriented=True):
    raw,jac = features(x,species,molecules,cell,oriented)
    basis = symmetry_basis()
    h = raw @ basis
    terms = monomials(model)
    energy = np.zeros(len(terms))
    deriv = np.zeros((len(raw),WIDTH,len(terms)))
    for t,term in enumerate(terms):
        factors = h[:,term]
        energy[t] = factors.prod(axis=1).sum()
        for j,k in enumerate(term):
            deriv[:,k,t] += np.prod(np.delete(factors,j,axis=1),axis=1)
    raw_deriv = basis @ deriv
    force = -(jac.T @ raw_deriv.reshape(len(raw)*WIDTH,-1))
    return energy,force


def predict(x, species, molecules, cell, checkpoint):
    model = str(checkpoint["model"])
    raw,jac = features(x,species,molecules,cell,bool(checkpoint["oriented"]))
    basis = symmetry_basis()
    h = raw @ basis
    grad = np.zeros_like(h)
    energy = float(checkpoint["offset_per_water"])*len(h)
    for coef,term in zip(checkpoint["coef"],monomials(model), strict=True):
        f = h[:,term]
        energy += coef*f.prod(axis=1).sum()
        for j,k in enumerate(term):
            grad[:,k] += coef*np.prod(np.delete(f,j,axis=1),axis=1)
    force = -(jac.T @ (grad @ basis.T).ravel()).reshape(-1,3)
    return energy,force
