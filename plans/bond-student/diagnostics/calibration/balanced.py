"""Fit the existing tabulated pair energy jointly to water E/F/stress residuals."""
import json
import sys
from fused_tail import LAB, EFS, NMAX, np, write_model

COMP = [(i, j) for i in range(3) for j in range(3)]
PACK = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def load(split):
    with np.load(LAB / f"tail_stats_{split}.npz") as f:
        data = dict(f)
    with np.load(EFS / f"{split}.fp32.npz") as f:
        np.testing.assert_array_equal(data["frame_id"], f["frame_id"])
        data["ye"] = f["E_resid"] / np.diff(f["frame_ptr"])
        data["ys"] = f["S_resid"].reshape(-1, 9)
    data["v"] = data["v"][:, [PACK.index(tuple(sorted(ij))) for ij in COMP]]
    return data


def score(db, coef, shift):
    force_loss = db["ss"] - 2*db["z"]@coef + np.einsum("i,fij,j->f",coef,db["G"],coef)
    e = db["ye"] - db["e"]@coef + shift
    stress = db["ys"] - db["v"]@coef
    return dict(E=float(1000*np.sqrt(np.mean(e**2))),
                F=float(1000*np.sqrt(force_loss.sum()/db["n"].sum())),
                S=float(1000*np.sqrt(np.mean(stress**2))))


def objective(db, close_weight=0.03):
    w = np.where(db["regime"] == "close", close_weight, 1.)
    Gf = np.tensordot(w, db["G"], axes=1)
    zf = w @ db["z"]
    lf = w @ db["ss"]
    E = db["e"] - np.average(db["e"], axis=0, weights=w)
    ye = db["ye"] - np.average(db["ye"], weights=w)
    ls = np.sum(w[:, None]*db["ys"]**2)
    le = w @ ye**2
    S, y = db["v"], db["ys"]
    ge = E.T @ (w[:, None]*E)
    ze = E.T @ (w*ye)
    gs = np.einsum("f,fci,fcj->ij", w,S,S,optimize=True)
    zs = np.einsum("f,fci,fc->i",w,S,y,optimize=True)
    return (Gf/lf, zf/lf, ge/le, ze/le, gs/ls, zs/ls), w


def run():
    tr, va = load("train"), load("valid")
    (gf,zf,ge,ze,gs,zs),w = objective(tr)
    zeros = np.zeros(3*NMAX)
    base = score(va, zeros, 0)
    rows = []
    for k in (12,24,36):
        ix = np.concatenate([np.arange(k) + i*NMAX for i in range(3)])
        penalty = np.tile(1 + (np.arange(k)/8)**4, 3)
        for we in (0.001, 0.01, 0.1):
            for ws in (0.001, 0.01, 0.1):
                G = (gf + we*ge + ws*gs)[np.ix_(ix,ix)]
                z = (zf + we*ze + ws*zs)[ix]
                for ridge in (0.0001, 0.003, 0.03):
                    d = zeros.copy()
                    d[ix] = np.linalg.solve(G + np.diag(ridge*np.diag(G)*penalty), z)
                    shift = float(np.average(tr["e"]@d-tr["ye"], weights=w))
                    rows.append((score(va,d,shift), (k,we,ws,ridge), d, shift))
    feasible = [row for row in rows if all(row[0][q] <= base[q] for q in base)]
    if not feasible:
        print("No joint validation improvement", base)
        return
    valid, params, coef, shift = min(feasible, key=lambda x:x[0]["F"])
    result = dict(valid_original=base, valid=valid, train=score(tr,coef,shift), 
                  parameters=dict(zip(("k","energy_weight","stress_weight","ridge"),params)),e0_shift=shift,
                  feasible=len(feasible),candidates=len(rows))
    if "--test-frozen" in sys.argv:
        frozen=json.loads((LAB/"balanced_selection.json").read_text())
        assert frozen["parameters"]==result["parameters"]
        result["test"]=score(load("test"),coef,shift)
        (LAB/"balanced_heldout.json").write_text(json.dumps(result,indent=2))
    else:
        (LAB/"balanced_selection.json").write_text(json.dumps(result,indent=2))
        write_model(coef,shift,params[0],LAB/"water_balanced_tail.loupt")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run()
