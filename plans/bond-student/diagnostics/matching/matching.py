"""Water matching test. Python 3 + NumPy. Run from any directory. No test split is read."""
import json
import re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / ".tmp_o" / "ws_hub" / "water_data"
SCORES = [(2.75, 0.30, 1.80, 0.27), (2.90, 0.37, 2.00, 0.31),
          (3.15, 0.40, 2.28, 0.35), (3.45, 0.48, 2.58, 0.39)]
TYPES = ["all_pairs", "different_h", "different_o", "matching"]


def headers(path):
    with path.open() as f:
        while line := f.readline():
            n = int(line)
            h = f.readline()
            yield h, [f.readline() for _ in range(n)]


def regime(h):
    return re.search(r'regime=(\w+)', h)[1]


def trajectory(h):
    original = re.search(r'trajectory_id=(\S+)', h)
    if original:
        return original[1]
    return re.search(r'base_frame_id=([^: ]+)', h)[1]


def minimum_image(v, cell, inv):
    f = v @ inv
    return (f - np.rint(f)) @ cell


def unpack(header, lines):
    props = re.search(r'Properties=(\S+)', header)[1].split(':')
    offset = 0
    layout = {}
    for k in range(0, len(props), 3):
        layout[props[k]] = offset
        offset += int(props[k+2])
    coords = np.array([s.split() for s in lines])
    species = coords[:,layout["species"]]
    def field(name, width):
        p = layout[name]
        return coords[:,p:p+width].astype(float)
    m = field("mol_id", 1)[:,0].astype(int)
    mid, m = np.unique(m, return_inverse=True)
    pos = field("pos", 3)
    order = np.lexsort((np.arange(len(m)), species != "O", m)).reshape(-1, 3)
    assert np.all(species[order] == np.array(["O", "H", "H"]))
    assert np.all(m[order] == np.arange(len(mid))[:,None])
    cell = np.fromstring(re.search(r'Lattice="([^"]+)', header)[1], sep=" ").reshape(3,3)
    O = pos[order[:,0]]
    arms = minimum_image(pos[order[:,1:]] - O[:,None,:], cell, np.linalg.inv(cell))
    return O, arms, cell, field("REF_forces", 3)[order].sum(axis=1)


def taper(r):
    t = np.clip((r-4.25)/0.95, 0, 1)
    return 1-10*t**3+15*t**4-6*t**5, -30*t*t*(1-t)**2/0.95


def gaussian(r, mu, sigma):
    g = np.exp(-0.5*((r-mu)/sigma)**2)
    return g, -g*(r-mu)/sigma**2


def env_features(O, arms, cell):
    n = len(O)
    raw = minimum_image(O[None,:,:]-O[:,None,:], cell, np.linalg.inv(cell))
    norms = np.linalg.norm(raw, axis=2)
    ii,jj = np.nonzero((norms < 5.2) & (norms > 1e-8))
    r = norms[ii,jj]
    d = raw[ii,jj]
    u = d/r[:,None]
    sw, dsw = taper(r)
    hvec = d[:,None,:]-arms[ii]
    rh = np.linalg.norm(hvec, axis=2)
    uh = hvec / rh[:,:,None]
    names, es, fs = [], [], []

    def add(name,e,dEdD):
        names.append(name)
        es.append(float(np.sum(e)))
        # Rigidly translating donor i or acceptor j holds the OH arm fixed.
        fs.append(np.stack([np.bincount(ii, g, n) - np.bincount(jj, g,n) for g in dEdD.T],axis=1))

    def sum_i(x):
        return np.bincount(ii, x, n)

    # Symmetric pair potential baseline. Summing both directed visits simply changes the fitted scale.
    for kind, vectors, centers in [
        ("OO", d[:,None,:], np.arange(2.4,5.21,0.35)),
        ("HO", hvec, np.arange(1.45,5.16,0.35)),
        ("HH", (d[:,None,None,:]+arms[jj,None,:,:]-arms[ii,:,None,:]).reshape(-1,4,3), np.arange(1.6,5.31,0.35)),
    ]:
        rr = np.linalg.norm(vectors,axis=2)
        direction = vectors / rr[:,:,None]
        for mu in centers:
            g, gp = gaussian(rr, mu, 0.35)
            grad = sw[:,None]*(gp[:,:,None]*direction).sum(axis=1) + (dsw*g.sum(axis=1))[:,None]*u
            add(f"pair_{kind}_{mu:.2f}",sw*g.sum(axis=1),grad)

    for k,(mu,sigma,mh,sh) in enumerate(SCORES):
        g,gp = gaussian(r,mu,sigma)
        h,hp = gaussian(rh,mh,sh)
        w = (sw*g)[:,None]*h
        dw = ((dsw*g+sw*gp)[:,None]*h)[:,:,None]*u[:,None,:] + ((sw*g)[:,None]*hp)[:,:,None]*uh
        col = w.sum(axis=1)
        row = np.stack([sum_i(x) for x in w.T],axis=1)
        total = row.sum(axis=1)
        sum_sq = sum_i((w*w).sum(axis=1))
        r_sq = (row*row).sum(axis=1)
        c_sq = sum_i(col*col)
        add(f"angle_{k}",total,dw.sum(axis=1))
        add(f"log_count_{k}",np.log1p(total),dw.sum(axis=1)/(1+total[ii,None]))
        options = {
            "all_pairs": ((total*total-sum_sq)/2, total[ii,None]-w),
            "different_h": ((total*total-r_sq)/2, total[ii,None]-row[ii]),
            "different_o": ((total*total-c_sq)/2, total[ii,None]-col[:,None]),
            "matching": ((total*total-r_sq-c_sq+sum_sq)/2,total[ii,None]-row[ii]-col[:,None]+w),
        }
        assert np.allclose(options["matching"][0], options["different_h"][0]+options["different_o"][0]-options["all_pairs"][0])
        for mode,(m2,dm) in options.items():
            assert m2.min() > -1e-10
            denom = 1+total+m2
            add(f"{mode}_{k}",np.log(denom),(((1+dm)/denom[ii,None])[:,:,None]*dw).sum(axis=1))
    return names,np.array(es),np.stack(fs,axis=-1)


def selected_training(path):
    reg = np.array([regime(h) for h,_ in headers(path)])
    chosen = []
    for label, budget in {"target":48,"hot":24,"close":12}.items():
        ids = np.where(reg==label)[0]
        chosen.extend(ids[np.linspace(0,len(ids)-1,budget,dtype=int)])
    return set(chosen)


def read_features(path, selected, fd=False):
    out = []
    worst = 0
    for idx,(head,lines) in enumerate(headers(path)):
        if selected is not None and idx not in selected: continue
        O,arms,cell,y = unpack(head,lines)
        names,es,f = env_features(O,arms,cell)
        if fd:
            eps = 2e-5
            for idx_o,axis in [(2,0),(7,1),(3,2)]:
                dis = np.zeros_like(O)
                dis[idx_o,axis] = eps
                d = (env_features(O+dis,arms,cell)[1]-env_features(O-dis,arms,cell)[1])/(2*eps)
                worst = max(worst,float(np.max(np.abs(f[idx_o,axis]+d))))
            assert worst < 2e-6, worst
            fd=False
        out.append((idx,regime(head),trajectory(head),f.reshape(-1,len(names)),y.ravel()))
    return names,out,worst


def main():
    trpath = DATA / "train_aug.xyz"
    names,tr,fd = read_features(trpath,selected_training(trpath),fd=True)
    names2,va,_ = read_features(DATA / "valid.xyz",None)
    assert names == names2
    assert not ({p[2] for p in tr} & {p[2] for p in va})
    X = np.vstack([p[3] for p in tr])
    y = np.concatenate([p[4] for p in tr])
    models={"angular_pair":[], **{z:[z] for z in TYPES}, "three_controls":TYPES[:3], "three_plus_matching":TYPES}
    out={"fitted_frames":len(tr),"training_indices":[int(p[0]) for p in tr],"validation_frames":len(va),
         "training_trajectories":len(set(p[2] for p in tr)),"validation_trajectories":len(set(p[2] for p in va)),
         "fd_max_abs":fd,"rmse_meV_per_angstrom":{}}
    for name,extra in models.items():
        ids=[i for i,n in enumerate(names) if n.startswith(("pair_","angle_","log_count_")) or
             any(n.startswith(z+"_") for z in extra)]
        a = X[:,ids]
        norms=np.linalg.norm(a,axis=0)
        a=a/norms
        # Fixed, scale-invariant Tikhonov penalty. Select no parameters on validation.
        b=np.linalg.solve(a.T@a + 1e-7*np.eye(len(ids)),a.T@y)/norms
        per=[(p[1],p[2],p[3][:,ids]@b-p[4]) for p in va]
        def metric(arrs):
            return float(1000*np.sqrt(np.mean(np.concatenate(arrs)**2)))
        out["rmse_meV_per_angstrom"][name]={"width":len(ids),"train":metric([X[:,ids]@b-y]),"valid":metric([p[2] for p in per]),
            **{z:metric([p[2] for p in per if p[0]==z]) for z in set(p[0] for p in per)},
            "by_trajectory":{z:metric([p[2] for p in per if p[1]==z]) for z in sorted(set(p[1] for p in per))}}
    (HERE/"results.json").write_text(json.dumps(out,indent=2))
    for k,v in out["rmse_meV_per_angstrom"].items():
        print(k, {a:round(b,3) for a,b in v.items() if isinstance(b,(float,int))})
    print("fd_max_abs",fd,"training and validation trajectories",out["training_trajectories"],out["validation_trajectories"])


if __name__=="__main__":
    main()
