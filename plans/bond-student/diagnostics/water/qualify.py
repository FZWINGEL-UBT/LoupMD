"""Compare the frozen bond/site model with OFF24 on an independently labeled trajectory."""
import argparse
import json
import re
from pathlib import Path
from atomic import SRC, load, np, scan, wrap
from nonlinear import HERE
from predict_water import predict


def frame(file, offset):
    species, pos, cell, force, ids, name = load(file, offset)
    file.seek(offset)
    file.readline()
    header = file.readline().decode()
    energy = float(re.search(r" REF_energy=(\S+)", header)[1])
    stress = np.array(json.loads(re.search(r' REF_stress="_JSON ([^"]+)"', header)[1]))
    return species, pos, cell, force, ids, name, energy, stress


def mean_energy_offset(model):
    path = SRC / "train_aug.xyz"
    records = scan(path)
    offsets, weights = [], []
    with path.open("rb") as f:
        for key, number in (("target", 32), ("hot", 16), ("close", 16)):
            matching = [off for off, regime in records if regime == key]
            for idx in np.linspace(0, len(matching)-1, number, dtype=int):
                sp, pos, cell, _, _, _, ref, _ = frame(f, matching[idx])
                energy, _ = model(sp, pos, cell)
                offsets.append((ref-energy) / len(sp))
                weights.append(.03 if key == "close" else 1.)
    return float(np.average(offsets, weights=weights))


def stress_fd(model, sp, pos, cell, h):
    stress = np.zeros((3, 3))
    for i, j in zip(*np.triu_indices(3)):
        strain = np.zeros((3, 3))
        strain[i, j] = h
        plus, _ = model(sp, pos @ (np.eye(3)+strain), cell @ (np.eye(3)+strain))
        minus, _ = model(sp, pos @ (np.eye(3)-strain), cell @ (np.eye(3)-strain))
        stress[i, j] = stress[j, i] = (plus-minus) / (2*h*abs(np.linalg.det(cell)))
    return stress


def molecule_errors(sp, pos, cell, ids, force_error):
    net, torque = [], []
    for mol in np.unique(ids):
        select = ids == mol
        center = pos[select & (sp=="O")][0]
        arms = wrap(pos[select]-center, cell, np.linalg.inv(cell))
        com = np.average(arms, axis=0, weights=np.where(sp[select]=="O",15.999,1.008))
        net.append(force_error[select].sum(axis=0))
        torque.append(np.cross(arms-com,force_error[select]).sum(axis=0))
    return np.array(net),np.array(torque)


def main(path):
    dimer = np.load(HERE/"bond_axis_h96_fit.npz")
    site = np.load(HERE/"site_axis_96_48_64.npz")
    def model(sp, pos, cell):
        return predict(sp,pos,cell,dimer,site)
    shift = mean_energy_offset(model)
    errors = {key:[] for key in ("E_meV_atom", "F_meV_A", "centermass_net_F_meV_A",
                                 "centermass_torque_meV","stress_meV_A3")}
    invariance = {}
    with path.open("rb") as f:
        for number,(offset,regime) in enumerate(scan(path)):
            sp,pos,cell,teacher,ids,_,ref_e,ref_s = frame(f,offset)
            energy,force = model(sp,pos,cell)
            ferr = force-teacher
            net,torque = molecule_errors(sp,pos,cell,ids,ferr)
            stress = stress_fd(model,sp,pos,cell,0.0005)
            for key,err in zip(errors,((energy-ref_e)/len(sp)+shift,ferr,net,torque,stress-ref_s)):
                errors[key].append(err)
            if number==0:
                # Combine a reflection, species permutation, translation and periodic image changes.
                rng=np.random.default_rng(42)
                perm=rng.permutation(len(sp))
                ortho,_=np.linalg.qr(rng.normal(size=(3,3)))
                if np.linalg.det(ortho)>0:
                    ortho[:,0] *= -1
                p=(pos[perm]+np.array([.7,.1,-.8])+rng.integers(-1,2,(len(sp),3))@cell)@ortho
                new_e,new_f=model(sp[perm],p,cell@ortho)
                invariance=dict(energy_abs_eV=float(abs(energy-new_e)),
                                force_rms_meV_A=float(1000*np.sqrt(np.mean((new_f-force[perm]@ortho)**2))),
                                net_force_eV_A=float(np.linalg.norm(force.sum(0))),
                                stress_halved_step_meV_A3=float(1000*np.max(abs(stress_fd(model,sp,pos,cell,.001)-stress))))
    return dict(frames=len(errors["F_meV_A"]),offset_fit_frames=64,offset_eV_atom=shift,
                rmse={key:float(1000*np.sqrt(np.mean(np.array(items)**2))) for key,items in errors.items()},
                first_frame_sanity=invariance)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("trajectory",type=Path)
    args.add_argument("output",type=Path)
    opts=args.parse_args()
    report=main(opts.trajectory)
    opts.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
