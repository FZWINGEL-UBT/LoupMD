"""Verify the scalar fold and angular ranks on 4 original water validation geometries."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEIGHTS = ROOT / "plans/bond-student/weights"
FRAMES = [0, 7, 21, 29]


def parse_model(path):
    rows = path.read_text().splitlines()
    options = dict(r.split()[1:] for r in rows if r.startswith("opt "))
    first = next(i for i, line in enumerate(rows) if line.startswith("params "))
    count = next(i for i, line in enumerate(rows) if line.startswith("slots "))
    weights = np.array(rows[first+1:], dtype=float)
    slots = {}
    for row in rows[count+1:count+1+int(rows[count].split()[1])]:
        name, pos, a, b = row.split()
        pos, a, b = map(int, (pos, a, b))
        slots[name] = weights[pos:pos+a*b].reshape(a, b)
    for name in ("mu", "istd"):
        slots[name] = np.fromstring(next(s for s in rows if s.startswith(name+" "))[len(name):],sep=" ")
    assert options["softnorm"] == options["l0"] == "0"
    return slots, int(options["nb"]), float(options["rc1"])


def frames(xyz):
    with xyz.open() as f:
        for idx in range(max(FRAMES)+1):
            n = int(f.readline())
            header = f.readline()
            rows = [f.readline().split() for _ in range(n)]
            if idx in FRAMES:
                pos = np.array([r[1:4] for r in rows], dtype=float)
                z = np.array([r[0] == "O" for r in rows], dtype=int)
                cell = np.fromstring(re.search(r'Lattice="([^"]+)',header)[1],sep=" ").reshape(3,3)
                yield z, pos, cell


def env(z, pos, cell, rcut, nb, transform):
    i, j = np.triu_indices(len(z),1)
    frac = (pos[j]-pos[i]) @ np.linalg.inv(cell)
    dr = (frac - np.rint(frac)) @ cell
    r = np.linalg.norm(dr,axis=1)
    ok = r < rcut
    i,j = np.r_[i[ok],j[ok]], np.r_[j[ok],i[ok]]
    t = np.tile(r[ok] / rcut,2)
    u = dr[ok] / r[ok,None]
    x,y,v = np.r_[u,-u].T
    harmonics = np.column_stack((np.ones_like(x), np.sqrt(3)*x, np.sqrt(3)*y, np.sqrt(3)*v,
                                 np.sqrt(15)*x*v, np.sqrt(15)*x*y, np.sqrt(5)*(y*y-(x*x+v*v)/2),
                                 np.sqrt(15)*y*v, np.sqrt(15)*(v*v-x*x)/2))
    radial = np.polynomial.chebyshev.chebvander(6*t/(1+2*t)-1,7)
    radial *= (1-21*t**5+35*t**6-15*t**7)[:,None]
    phi = radial[:,:nb] if transform is None else radial @ transform.T
    G = np.zeros((len(z),2,9,nb))
    np.add.at(G,(i,z[j]),harmonics[:,:,None]*phi[:,None,:])
    return G.transpose(0,2,1,3).reshape(len(z),9,2*nb)


def check(name, xyz, transform=None):
    a, nb, rc = parse_model(WEIGHTS / (name+".loupt"))
    c0 = a["C1_0"].reshape(2,2*nb,16)
    head = (a["W1"][:,:16] * a["istd"][:16]).T
    intercept = -a["mu"][:16] @ head
    projected = c0 @ head
    scalar = np.zeros(3)
    singulars = {}
    rng = np.random.default_rng(20261205)
    for s in range(2):
        banks = []
        for l in (0,1,2):
            w = projected[s] if l == 0 else a[f"C1_{l}"].reshape(2,2*nb,16)[s] @ a[f"Wp_{l}"].T
            sv = np.linalg.svd(w,compute_uv=False)
            evidence={"rank":int(np.linalg.matrix_rank(w)),"smallest_over_largest":float(sv[-1]/sv[0])}
            if l:
                # Set all other angular inputs to zero and vary a single magnetic
                # component. Its degree-two hidden-preactivation coefficient is
                # the learned linear combination of (g.p_k)(g.q_k). A direction
                # dropped by any exact global linear reduction must lie in the
                # common nullspace of these Hessians, even when cubics are present.
                selector=slice(16+8*(l-1),16+8*l)
                hweights=a["W1"][:,selector]*a["istd"][selector]
                local=np.einsum("ik,jk,hk->hij",w[:,:8],w[:,8:16],hweights)
                blocks=(local+local.transpose(0,2,1)).reshape(-1,w.shape[0])
                singular=np.linalg.svd(blocks,compute_uv=False)
                evidence.update(common_quadratic_hidden_nullity=int(w.shape[0]-np.linalg.matrix_rank(blocks)),
                                quadratic_hidden_smallest_over_largest=float(singular[-1]/singular[0]))
            banks.append(evidence)
        singulars["HO"[s]] = banks
    count = 0
    for z, pos, cell in frames(xyz):
        G = env(z,pos,cell,rc,nb,transform)
        for s in range(2):
            geom = G[z==s,0]
            old = (geom @ c0[s] - a["mu"][:16]) @ head
            new = geom @ projected[s] + intercept
            cotangent = rng.normal(size=old.shape)
            g1 = (cotangent @ head.T) @ c0[s].T
            g2 = cotangent @ projected[s].T
            scalar = np.maximum(scalar,[np.max(np.abs(old-new)),np.max(np.abs(g1-g2)),np.max(np.abs(old))])
            count += len(geom)
    return {"atom_environments":count,"nb":nb,"scalar_preactivation_max_abs_delta":float(scalar[0]),
            "scalar_raw_density_adjoint_max_abs_delta":float(scalar[1]),
            "scalar_preactivation_max_abs":float(scalar[2]),"linear_ranks_l012":singulars}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--xyz",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    scores = {
        "water_s23n05w_original":check("water_s23n05w_original",args.xyz),
        "water_radial4_calibrated_table":check("water_radial4_calibrated_table",args.xyz,np.loadtxt(WEIGHTS/"water_radial4_basis.txt")),
        "water_wave15_deployed_fit":check("water_wave15_deployed_fit",args.xyz),
    }
    args.out.write_text(json.dumps(scores,indent=2)+"\n")
    print(json.dumps(scores,indent=2))
