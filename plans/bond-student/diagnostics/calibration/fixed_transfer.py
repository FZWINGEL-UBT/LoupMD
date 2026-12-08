"""Transfer the preselected contact-aware pair calibration hyperparameters to a new checkpoint."""
from balanced import load, objective, write_model, score, LAB, NMAX, json, np

train=load("train")
(gf,zf,ge,ze,gs,zs),w=objective(train,0.3)
G=gf+.01*ge+.01*gs
rhs=zf+.01*ze+.01*zs
penalty=np.diag(G)*np.tile(1+(np.arange(NMAX)/8)**4,3)
d=np.linalg.solve(G+np.diag(.0001*penalty),rhs)
shift=float(np.average(train["e"]@d-train["ye"],weights=w))
write_model(d,shift,NMAX,LAB/"fixed.loupt")
rows={split:score(load(split),d,shift) for split in ("train","valid","test")}
(LAB/"fixed_transfer.json").write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
