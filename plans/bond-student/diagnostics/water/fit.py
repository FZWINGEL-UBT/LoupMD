"""CPU rigid-translation water force diagnostic. From this checkout run python plans/bond-student/diagnostics/water/fit.py."""
from pathlib import Path
import re
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / ".tmp_o/ws_hub/water_data"
WIDTH = 7
MODES = ("control", "axis", "axis_extra", "axis_transverse")
NANG = (8, 8, 10, 10)
RC = 4.5


def scan(path):
    with path.open("rb") as file:
        rows = []
        while True:
            offset = file.tell()
            atom_count = file.readline()
            if not atom_count:
                return rows
            n = int(atom_count)
            header = file.readline().decode()
            rows.append((offset, re.search(r" regime=(\w+)", header)[1]))
            for _ in range(n):
                file.readline()


def frame(file, offset):
    file.seek(offset)
    n = int(file.readline())
    header = file.readline().decode()
    cell = np.fromstring(re.search(r'Lattice="([^"]+)', header)[1], sep=" ").reshape(3, 3)
    props = re.search(r"Properties=([^ ]+)", header)[1].split(":")
    offsets = {}
    k = 0
    for prop, _, width in zip(props[::3], props[1::3], props[2::3]):
        offsets[prop] = k
        k += int(width)
    rows = [file.readline().decode().split() for _ in range(n)]
    species = np.array([r[0] for r in rows])
    vals = np.array([r[1:] for r in rows], dtype=float)
    s = offsets["pos"] - 1
    x = vals[:, s:s+3]
    s = offsets["REF_forces"] - 1
    forces = vals[:, s:s+3]
    ids = vals[:, offsets["mol_id"]-1].astype(int)
    # Sort by molecule, then oxygen before hydrogen. The H-order is immaterial.
    order = np.lexsort((species == "H", ids))
    ids = ids[order].reshape(-1, 3)
    assert np.all(ids == ids[:, :1])
    sp = species[order].reshape(-1, 3)
    assert np.all(sp[:, 0] == "O") and np.all(sp[:, 1:] == "H")
    pos = x[order].reshape(-1, 3, 3)
    obs = forces[order].reshape(-1, 3, 3).sum(1)
    inv = np.linalg.inv(cell)
    arms = pos[:, 1:] - pos[:, :1]
    arms -= np.rint(arms @ inv) @ cell
    arms /= np.linalg.norm(arms, axis=-1, keepdims=True)
    frame_id = re.search(r" frame_id=([^ ]+)", header)[1]
    return pos[:, 0], arms, cell, obs, frame_id


def basis(oxygen, arms, cell, mode, gradients=True):
    i, j = np.triu_indices(len(oxygen), k=1)
    diff = oxygen[j] - oxygen[i]
    diff -= np.rint(diff @ np.linalg.inv(cell)) @ cell
    dist = np.linalg.norm(diff, axis=1)
    keep = dist < RC
    i, j, dist = i[keep], j[keep], dist[keep]
    axis = diff[keep] / dist[:, None]
    left, right = arms[i], arms[j]
    if mode:
        xl = np.einsum("bac,bc->ba", left, axis)
        xr = -np.einsum("bac,bc->ba", right, axis)
        dl, dr = left, -right
    else:
        # Equally wide reference. Each O-H set is projected on the OTHER water's
        # bisector. All arm/arm orientation information is independent of O-O direction.
        dl = np.zeros_like(left)
        dr = np.zeros_like(right)
        ul, ur = left.sum(1), right.sum(1)
        ul /= np.linalg.norm(ul, axis=1, keepdims=True)
        ur /= np.linalg.norm(ur, axis=1, keepdims=True)
        xl = np.einsum("bac,bc->ba", left, ur)
        xr = np.einsum("bac,bc->ba", right, ul)
    l, r = xl.mean(1), xr.mean(1)
    q, v = (xl*xl).mean(1), (xr*xr).mean(1)
    u, w = dl.mean(1), dr.mean(1)
    dq = np.einsum("ba,bac->bc", xl, dl)
    dv = np.einsum("ba,bac->bc", xr, dr)
    orient = np.einsum("bc,bc->b", left.mean(1), right.mean(1))
    h = np.column_stack((np.ones_like(l), orient, l+r, q+v, l*r, q*v, l*v+r*q,
                         (xl**3+xr**3).mean(1)))
    g = np.stack((0*u, 0*u, u+w, dq+dv, r[:,None]*u+l[:,None]*w,
                  v[:,None]*dq+q[:,None]*dv, v[:,None]*u+l[:,None]*dv+q[:,None]*w+r[:,None]*dq,
                  1.5*np.einsum("ba,bac->bc", xl*xl, dl)+1.5*np.einsum("ba,bac->bc", xr*xr, dr)), axis=1)
    if mode == 2:
        cl, cr = (xl**3).mean(1), (xr**3).mean(1)
        dcl = 1.5*np.einsum("ba,bac->bc", xl*xl, dl)
        dcr = 1.5*np.einsum("ba,bac->bc", xr*xr, dr)
        ex1 = cl*cr
        ex2 = (xl**4+xr**4).mean(1)
        dx1 = cr[:,None]*dcl+cl[:,None]*dcr
        dx2 = 2*np.einsum("ba,bac->bc", xl**3, dl)+2*np.einsum("ba,bac->bc", xr**3, dr)
    if mode == 3:
        # D_ab is transverse dot product. xr is signed toward the other endpoint.
        l3, r3 = xl[:,:,None], xr[:,None,:]
        prod = l3*r3
        dprod = dl[:,:,None,:]*r3[:,:,:,None]+dr[:,None,:,:]*l3[:,:,:,None]
        dots = np.einsum("bac,bdc->bad", left, right)+prod
        ex1 = (prod*dots).mean((1,2))
        dx1 = (dprod*(dots+prod)[:,:,:,None]).mean((1,2))
        ss = (1-l3*l3)*(1-r3*r3)
        dss = -2*(l3*(1-r3*r3))[:,:,:,None]*dl[:,:,None,:]-2*(r3*(1-l3*l3))[:,:,:,None]*dr[:,None,:,:]
        ex2 = (2*dots*dots-ss).mean((1,2))
        dx2 = (4*dots[:,:,:,None]*dprod-dss).mean((1,2))
    if mode >= 2:
        h = np.column_stack((h, ex1, ex2))
        g = np.concatenate((g, np.stack((dx1,dx2),axis=1)),axis=1)
    assert h.shape[1] == NANG[mode]
    t = dist / RC
    cut = 1 - 10*t**3 + 15*t**4 - 6*t**5
    dcut = (-30*t*t + 60*t**3 - 30*t**4)/RC
    delta = dist[:,None] - np.linspace(2.4, RC, WIDTH)[None,:]
    gauss = np.exp(-0.5*(delta/0.32)**2)
    rad = cut[:,None]*gauss
    if not gradients:
        return (rad.T @ h).ravel()
    grad = np.einsum("br,ba,bc->bcra", dcut[:,None]*gauss-rad*delta/0.32**2, h, axis)
    tangent = g-np.einsum("bac,bc->ba", g, axis)[:,:,None]*axis[:,None,:]
    grad += np.einsum("br,bac->bcra", rad/dist[:,None], tangent)
    grad = grad.reshape(len(i), 3, WIDTH*NANG[mode])
    design = np.zeros((len(oxygen), 3, WIDTH*NANG[mode]))
    np.add.at(design, i, grad)
    np.add.at(design, j, -grad)
    return design.reshape(-1, WIDTH*NANG[mode])


def fit():
    rows = {}
    for split, filename in (("train","train_aug.xyz"),("valid","valid.xyz"),("test","teacher-test.xyz")):
        sequence = scan(SRC/filename)
        groups = {tag:[off for off,reg in sequence if reg==tag] for tag in {reg for _,reg in sequence}}
        if split == "train":
            groups = {tag:[val[k] for k in np.linspace(0,len(val)-1,{"target":40,"hot":20,"close":20}[tag],dtype=int)] for tag,val in groups.items()}
        rows[split] = [(tag,off,filename) for tag,val in sorted(groups.items()) for off in val]
    trained_ids = set()
    disjoint_ids = set()
    weights = None
    for split,selected in rows.items():
        accum = [np.zeros((WIDTH*n,WIDTH*n)) for n in NANG]
        rhs = [np.zeros(WIDTH*n) for n in NANG]
        stats = {}
        with (SRC/selected[0][2]).open("rb") as f:
            for idx,(tag,off,_) in enumerate(selected):
                pos,arms,cell,obs,fid = frame(f,off)
                if split == "train":
                    trained_ids.add(fid)
                else:
                    assert fid not in trained_ids and fid not in disjoint_ids
                    disjoint_ids.add(fid)
                y = obs.ravel()
                stat = stats.setdefault(tag, np.zeros(3+len(MODES)))
                stat[:3] += [1,len(y),y@y]
                for d in range(len(MODES)):
                    x = basis(pos,arms,cell,d)
                    if split == "train":
                        accum[d] += x.T@x
                        rhs[d] += x.T@y
                    else:
                        res = x@weights[d]-y
                        stat[3+d] += res@res
                    if split == "train" and idx==0:
                        dx = 1e-5
                        plus,minus=pos.copy(),pos.copy()
                        plus[0,0]+=dx
                        minus[0,0]-=dx
                        fd = (basis(minus,arms,cell,d,False)-basis(plus,arms,cell,d,False))/(2*dx)
                        error = np.max(np.abs(fd-x[0]))
                        print(f"FD max abs derivative error {d=} {error:.3g}")
                        assert error < 1e-6
        if split == "train":
            weights=[]
            for gram,b in zip(accum,rhs):
                scale = np.sqrt(np.diag(gram))
                # Normalize feature columns first. Same predetermined ridge for both arms.
                weights.append(np.linalg.solve(gram/scale[:,None]/scale[None,:]+1e-6*np.eye(len(b)),b/scale)/scale)
            print("Train frames", {tag:int(s[0]) for tag,s in stats.items()})
        else:
            stats["all"] = sum(stats.values())
            print("Model order: zero " + " ".join(MODES))
            for tag, values in sorted(stats.items()):
                count,dim = values[:2]
                scores = " ".join(f"{1000*(s/dim)**0.5:.2f}" for s in values[2:])
                print(f"{split} {tag} frames={count:.0f} molecules={dim/3:.0f} component RMS [meV/A]: {scores}")


if __name__ == "__main__":
    fit()
