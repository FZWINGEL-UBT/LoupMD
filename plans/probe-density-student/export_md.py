"""Export validation cell, monomials, and a CPU reference for the CUDA NVE check."""
import sys
from pathlib import Path

import numpy as np
from fit_probe import ROOT, samples
from probe_density import monomials, predict, wrapped


def main(folder):
    a,F,E,reg,fid = next(samples(ROOT/".tmp_o/ws_hub/water_data/valid.xyz"))
    x,sp,ids,cell = a
    diag = np.diag(cell)
    if not np.allclose(cell,np.eye(3)*diag[0]):
        raise ValueError("The benchmark expects a cubic seed cell.")
    order = np.lexsort((sp=="H",ids)).reshape(-1,3)
    o = x[order[:,0]]
    mol = (o%diag)[:,None,:]+wrapped(x[order]-o[:,None,:],cell,np.linalg.inv(cell))
    w = dict(np.load(folder/"weights.npz"))
    w["offset_per_water"] = 0.
    ref,force = predict(*a,w)
    terms = monomials(str(w["model"]))
    with (folder/"md-input.bin").open("wb") as file:
        np.array([len(order),len(terms)],dtype="<i4").tofile(file)
        np.array([diag[0],ref],dtype="<f8").tofile(file)
        mol.astype("<f8").tofile(file)
        force[order].astype("<f8").tofile(file)
        for term,coef in zip(terms,w["coef"],strict=True):
            np.array([len(term),*term,*([0]*(6-len(term)))],dtype="<i4").tofile(file)
            np.array([coef],dtype="<f4").tofile(file)


if __name__=="__main__":
    main(Path(sys.argv[1]))
