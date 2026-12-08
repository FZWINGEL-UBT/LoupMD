"""Fit extra radial degrees of freedom in the existing water tail, frozen network.

The WS inference path tabulates Wt at load time. K adds training coefficients but
does not enlarge the force kernel's 128-interval per-pair Hermite table.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
LAB = Path(os.environ.get("LOUPT_PAIR_OUT", ROOT / ".tmp_o/design_local"))
DATA = Path(os.environ.get("LOUPT_PAIR_DATA", ROOT / ".tmp_o/ws_hub/water_data"))
EXP = ROOT / ".tmp_o/design_resid/exports/s23n05w"
CHECKPOINT = Path(os.environ.get("LOUPT_PAIR_CHECKPOINT",
                                 ROOT / "plans/bond-student/weights/water_s23n05w_original.loupt"))
EFS = Path(os.environ.get("LOUPT_PAIR_EFS", EXP / "efs"))
NMAX = 36
options = {row[1]:row[2] for line in CHECKPOINT.read_text().splitlines() if (row:=line.split())[:1]==["opt"]}
RC = float(options["tail_rc"])
AMP = float(options["tail_amp"])


def basis(r):
    x = r / RC
    t = 2*x-1
    env = (1-x*x)**3
    denv = -6*x*(1-x*x)**2 / RC
    cheb = np.polynomial.chebyshev.chebvander(t, NMAX-1)
    U = np.empty_like(cheb)
    U[:, 0], U[:, 1] = 1, 2*t
    for k in range(2, NMAX):
        U[:, k] = 2*t*U[:, k-1]-U[:, k-2]
    deriv = denv[:, None]*cheb
    deriv[:, 1:] += env[:, None] * U[:, :-1] * (2/RC*np.arange(1, NMAX))
    return AMP * env[:, None]*cheb, AMP * deriv


def features(pos, cell, sp):
    n = len(sp)
    inverse = np.linalg.inv(cell)
    assert 2*RC < np.min(1/np.linalg.norm(inverse, axis=0))
    dis = pos[:, None, :] - pos[None, :, :]
    dis -= np.rint(dis @ inverse) @ cell
    dist = np.einsum("ijk,ijk->ij", dis, dis)
    i, j = np.nonzero(np.triu(dist < RC**2, 1))
    d = -dis[i, j]
    r = np.sqrt(dist[i, j])
    u = d/r[:, None]
    energy, derivative = basis(r)
    pk = sp[i] + sp[j]  # 0 H/H, 1 H/O, 2 O/O
    force = np.zeros((n, 3, 3*NMAX))
    E = np.zeros((3, NMAX))
    V = np.zeros((6, 3, NMAX))
    for kind in range(3):
        sel = pk == kind
        iv, jv = i[sel], j[sel]
        dv, uv = derivative[sel], u[sel]
        E[kind] = energy[sel].sum(axis=0)/n
        for axis in range(3):
            part = uv[:, axis, None]*dv
            for k in range(NMAX):
                force[:, axis, kind*NMAX + k] = (np.bincount(iv, weights=part[:, k], minlength=n)
                                                  -np.bincount(jv, weights=part[:, k], minlength=n))
        for q, (a, b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            V[q, kind] = (uv[:, a]*d[sel, b]) @ dv / abs(np.linalg.det(cell))
    return force.reshape(3*n, -1), E.ravel(), V.reshape(6, -1)


def prepare(split, filename):
    LAB.mkdir(parents=True, exist_ok=True)
    archive = np.load(EFS / (split+".fp32.npz"))
    ptr, labels, pred, ids = (archive[k] for k in ("frame_ptr","F_ref","F_pred","frame_id"))
    groups = []
    with (DATA / filename).open(encoding="utf-8") as f:
        for idx, frame_id in enumerate(ids):
            n = int(f.readline())
            head = f.readline()
            name = re.search(r"frame_id=(\S+)", head).group(1)
            assert name == frame_id and n == ptr[idx+1]-ptr[idx]
            cell = np.fromstring(re.search(r'Lattice="([^"]+)', head).group(1), sep=" ").reshape(3,3)
            atoms = [f.readline().split(maxsplit=4)[:4] for _ in range(n)]
            sp = np.array([a[0]=="O" for a in atoms], dtype=int)
            pos = np.array([a[1:] for a in atoms], float)
            A, e, v = features(pos, cell, sp)
            y = (labels[ptr[idx]:ptr[idx+1]]-pred[ptr[idx]:ptr[idx+1]]).ravel()
            groups.append((A.T@A, A.T@y, y@y, len(y), e, v, str(archive["regime"][idx])))
        assert not f.readline()
    out = {k:np.array([row[j] for row in groups]) for j,k in enumerate(("G","z","ss","n","e","v","regime"))}
    out["frame_id"] = ids
    np.savez(LAB/("tail_stats_"+split), **out)


def solve(train, k, ridge):
    ix = np.concatenate([np.arange(k) + i*NMAX for i in range(3)])
    w = np.where(train["regime"]=="close", .03, 1.)
    G = np.tensordot(w, train["G"], axes=1)[np.ix_(ix, ix)]
    z = (w @ train["z"])[ix]
    scale = np.sqrt(np.maximum(np.diag(G),1.e-12))
    gn = G/np.outer(scale,scale)
    # Penalize high frequency excursions. Compare actual held-out E and stress before adoption.
    R = np.tile(1 + (np.arange(k)/8)**4, 3)
    delta = np.zeros(3*NMAX)
    delta[ix] = np.linalg.solve(gn + np.diag(ridge*R), z/scale)/scale
    shift = np.average(train["e"] @ delta, weights=w)
    return delta, shift


def score(stats, d, shift):
    loss = stats["ss"] - 2*stats["z"]@d + np.einsum("i,fij,j->f",d,stats["G"],d)
    e = stats["e"]@d-shift
    v = stats["v"]@d
    def rms(x): return float(1000*np.sqrt(np.mean(x*x)))
    scores = {}
    for tag in ("all", *np.unique(stats["regime"])):
        sel = np.ones(len(loss),bool) if tag=="all" else stats["regime"]==tag
        scores[tag] = float(1000*np.sqrt(loss[sel].sum()/stats["n"][sel].sum()))
    return {"F":scores,"delta_E_meV_atom_rms":rms(e),"delta_stress_meV_A3_rms":rms(v)}


def write_model(d, shift, k, outfile):
    lines = CHECKPOINT.read_text().splitlines()
    off, paircount, k0 = map(int,next(l for l in lines if l.startswith("Wt ")).split()[1:])
    m = next(j for j,l in enumerate(lines) if l.startswith("params "))
    p = int(lines[m].split()[1])
    assert paircount == 3 and 0 < k0 <= k <= NMAX and p == off + paircount*k0
    value = np.zeros((3,k))
    value[:, :k0] = np.array(lines[m+1+off:m+1+p],float).reshape(3,k0)
    value += d.reshape(3,NMAX)[:, :k]
    headers = lines[:m]
    for j,l in enumerate(headers):
        if l.startswith("Wt "): headers[j] = f"Wt {off} 3 {k}"
        if l.startswith("opt tail_k "): headers[j] = f"opt tail_k {k}"
        if l.startswith("e0 "): headers[j] = "e0 "+" ".join(f"{float(x)-shift:.17g}" for x in l.split()[1:])
    headers.append(f"params {off+3*k}")
    outfile.write_text("\n".join(headers+lines[m+1:m+1+off]+[f"{a:.17g}" for a in value.ravel()])+"\n")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prep", choices=["train","valid","test"])
    parser.add_argument("--test-winner", action="store_true")
    args = parser.parse_args()
    if args.prep:
        prepare(args.prep, {"train":"train_aug.xyz","valid":"valid.xyz","test":"teacher-test.xyz"}[args.prep])
        return
    tr,va = (np.load(LAB/("tail_stats_"+s+".npz")) for s in ("train","valid"))
    if args.test_winner:
        best=json.loads((LAB/"tail_frozen.json").read_text())
        d,e0=solve(tr,best["k"],best["ridge"])
        print(json.dumps(score(np.load(LAB/"tail_stats_test.npz"),d,e0)))
        return
    result = []
    for k in (12,24,36):
        for ridge in (1e-3,1e-2,1e-1):
            d,shift=solve(tr,k,ridge)
            result.append(dict(k=k,ridge=ridge,valid=score(va,d,shift),train=score(tr,d,shift),e0_shift=shift))
    base = score(va,np.zeros(3*NMAX),0)
    # Select on nominal validation with conservative perturbation limits. Energy/stress errors
    # themselves must subsequently be checked by the native evaluator.
    candidates=[r for r in result if r["valid"]["delta_E_meV_atom_rms"]<=1 and r["valid"]["delta_stress_meV_A3_rms"]<=.2]
    best = min(candidates,key=lambda r:r["valid"]["F"]["all"]) if candidates else None
    print(json.dumps(dict(baseline=base,best=best,grid=[(x["k"],x["ridge"],x["valid"]["F"]["all"]) for x in result]),indent=2))
    (LAB/"tail_results.json").write_text(json.dumps(dict(base=base,grid=result),indent=2))
    if best and best["valid"]["F"]["all"] < base["F"]["all"]:
        (LAB/"tail_frozen.json").write_text(json.dumps(best,indent=2))
        d,shift=solve(tr,best["k"],best["ridge"])
        write_model(d,shift,best["k"],LAB/"water_fused_tail.loupt")


if __name__=="__main__":
    run()
