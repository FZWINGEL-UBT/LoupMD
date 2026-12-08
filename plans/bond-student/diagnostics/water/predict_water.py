"""Use the fitted standalone water model on periodic H/O extxyz without mol_id or labels."""
import argparse
import re
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
from nonlinear import HERE,np,backbone,design_geom

spec=spec_from_file_location("water_site_head",HERE/"site.py")
site=module_from_spec(spec);spec.loader.exec_module(site)


def geometry(path,frame):
    if frame < 0:
        raise ValueError("The frame index must be nonnegative.")
    with path.open() as f:
        for nframe in range(frame+1):
            line=f.readline()
            if not line:raise ValueError(f"No frame {frame} in {path}")
            n=int(line)
            header=f.readline()
            props=re.search(r"Properties=([^ ]+)",header)[1].split(":")
            offs={};off=0
            for name,size in zip(props[::3],props[2::3]):offs[name]=off;off+=int(size)
            cell=np.fromstring(re.search(r'Lattice="([^"]+)',header)[1],sep=" ").reshape(3,3)
            rows=[f.readline().split() for _ in range(n)]
    periodic = re.search(r'\bpbc\s*=\s*"([^"]+)"', header, re.I)
    if periodic and periodic[1].lower().split() not in (["t"]*3, ["true"]*3, ["1"]*3):
        raise ValueError("This model expects a fully periodic water cell.")
    sp=np.array([row[offs["species"]] for row in rows]);s=offs["pos"]
    if set(sp)!={"H","O"}:raise ValueError("The water prototype is fitted only for H/O.")
    return sp,np.array([row[s:s+3] for row in rows],float),cell


def predict(sp,x,cell,dimer,site_w,mode="axis",gram=False):
    heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    if np.min(heights) <= 8.8:
        raise ValueError("Each periodic cell height must exceed twice the 4.4 Å cutoff.")
    g,s=design_geom(sp,x,cell,mode,"gram" if gram else True)
    be,B=backbone(sp,x,cell)
    aa=(g[0].astype('d')-dimer["center"])/dimer["scale"]
    hd=np.tanh(aa@dimer["W"]+dimer["b"])
    sx=(s[0].astype('d')-site_w["center"])/site_w["scale"]
    hs=np.tanh(sx@site_w["W"]+site_w["b"])
    co=site_w["coef"];nb=44+dimer["W"].shape[-1]
    energy=be@co[:44]+g[2].astype('d')@hd@co[44:nb]+hs.sum(0)@co[nb:]
    inp=[((*g,be,B,np.zeros_like(x,dtype='f'),None,None),s)]
    site.prep(inp,site_w["center"],site_w["scale"],dimer)
    forces=site.forward(inp[0],site_w["W"],site_w["b"],co,False)
    return energy,forces


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("xyz",type=Path);p.add_argument("--frame",type=int,default=0);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--dimer",type=Path,default=HERE/"bond_axis_h96_fit.npz")
    p.add_argument("--site",type=Path,default=HERE/"site_axis_96_48_64.npz")
    a=p.parse_args();sp,x,cell=geometry(a.xyz,a.frame)
    energy,forces=predict(sp,x,cell,np.load(a.dimer),np.load(a.site))
    np.savez(a.output,E_eV=energy,F_eV_A=forces,species=sp)
    print(f"{len(sp)} atoms, E={energy:.9f} eV up to an unfitted constant, F saved to {a.output}")
