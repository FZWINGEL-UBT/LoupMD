"""Use training contact labels to protect the close-contact regime in the pair-table fit."""
from balanced import load, objective, write_model, LAB, NMAX, np, json


def main():
    tr,va=load("train"),load("valid")
    close={key:value[tr["regime"]=="close"] for key,value in tr.items()}
    zero=np.zeros(3*NMAX)
    base,base_close=score_fast(va,zero,0),score_fast(close,zero,0)
    best=None
    for cw in (.10,.30,1.,3.):
        (gf,zf,ge,ze,gs,zs),w=objective(tr,cw)
        for k in (16,24,36):
            ix=np.concatenate([np.arange(k)+j*NMAX for j in range(3)])
            for we in (.001,.01,.1):
                for ws in (.001,.01,.1):
                    G=(gf+we*ge+ws*gs)[np.ix_(ix,ix)]
                    z=(zf+we*ze+ws*zs)[ix]
                    R=np.diag(G)*np.tile(1+(np.arange(k)/8)**4,3)
                    for ridge in (.0001,.003):
                        d=zero.copy()
                        d[ix]=np.linalg.solve(G+np.diag(R*ridge),z)
                        shift=float(np.average(tr["e"]@d-tr["ye"],weights=w))
                        valid=score_fast(va,d,shift)
                        contact=score_fast(close,d,shift)
                        if any(valid[key]>=base[key] or contact[key]>=base_close[key] for key in base):
                            continue
                        # Reward equal absolute gains on ordinary validation and close-contact training.
                        gain=base["F"]-valid["F"]+base_close["F"]-contact["F"]
                        if best is None or gain>best[0]:
                            best=(gain,dict(k=k,close_weight=cw,energy_weight=we,stress_weight=ws,ridge=ridge,
                                valid=valid,train_close=contact,base=base,base_train_close=base_close),d,shift)
    if best is None:
        print("No joint improvement")
        return
    _,meta,d,shift=best
    print(json.dumps(meta,indent=2))
    (LAB/"close_aware_selection.json").write_text(json.dumps(meta,indent=2))
    write_model(d,shift,meta["k"],LAB/"water_close_aware.loupt")


def score_fast(db,d,shift):
    if "_g" not in db:
        db["_g"],db["_z"],db["_ss"],db["_n"]=db["G"].sum(0),db["z"].sum(0),db["ss"].sum(),db["n"].sum()
    loss=db["_ss"]-2*db["_z"]@d+d@db["_g"]@d
    return dict(E=float(1000*np.sqrt(np.mean((db["ye"]-db["e"]@d+shift)**2))),
                F=float(1000*np.sqrt(loss/db["_n"])),
                S=float(1000*np.sqrt(np.mean((db["ys"]-db["v"]@d)**2))))


if __name__=="__main__":
    main()
