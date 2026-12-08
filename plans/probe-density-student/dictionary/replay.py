"""Replay the released water checkpoint on four fixed local teacher splits, including cell derivatives."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
from predict_water import WaterDictionary, labelled_frames


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(model, path):
    f_sq, f_abs, f_count, energies, stress, pressure = 0.0, 0.0, 0, [], [], []
    regimes = {}
    for header, species, x, cell, reference in labelled_frames(path):
        energy, forces, sigma = model.evaluate(species, x, cell)
        error = forces-reference
        sq = np.vdot(error, error)
        f_sq += sq
        f_abs += np.abs(error).sum()
        f_count += error.size
        regime = re.search(r" regime=(\S+)", header)[1]
        entry = regimes.setdefault(regime, [0.0, 0])
        entry[0] += sq
        entry[1] += error.size
        energies.append((energy-float(re.search(r" REF_energy=(\S+)", header)[1]))/len(species))
        target = np.array(json.loads(re.search('REF_stress="_JSON (.*?)"', header)[1]))
        stress.append(sigma-target)
        pressure.append(-np.trace(sigma-target)/3)
    return {"frames": len(energies), "force_RMSE_meV_A": 1000*np.sqrt(f_sq/f_count),
            "force_MAE_meV_A": 1000*f_abs/f_count,
            "force_RMSE_by_regime_meV_A": {k:1000*np.sqrt(v[0]/v[1]) for k,v in regimes.items()},
            "energy_RMSE_meV_atom": 1000*np.sqrt(np.mean(np.square(energies))),
            "stress_9_RMSE_meV_A3": 1000*np.sqrt(np.mean(np.square(stress))),
            "pressure_bias_meV_A3": 1000*np.mean(pressure), "sha256": sha(path)}


def conservation(model, source):
    rng = np.random.default_rng(12877)
    results = []
    for num, (header, species, x, cell, _) in enumerate(labelled_frames(source)):
        if num not in (0, 18, 29):
            continue
        energy, f, sigma = model.evaluate(species, x, cell)
        directions = rng.normal(size=(4,)+x.shape)
        directions /= np.linalg.norm(directions, axis=(1,2), keepdims=True)
        fd = []
        for v in directions:
            ep, em = [model.evaluate(species, x+sign*1e-4*v, cell)[0] for sign in (1, -1)]
            fd.append(abs((ep-em)/2e-4 + np.vdot(v, f)))
        order = rng.permutation(len(species))
        rotation, _ = np.linalg.qr(rng.normal(size=(3,3)))
        er, fr, sr = model.evaluate(species[order], (x@rotation)[order]+[0.38,0.67,0.91], cell@rotation)
        numerical = np.zeros((3,3))
        for a,b in zip(*np.triu_indices(3)):
            direction = np.zeros((3,3))
            direction[a,b] = 1e-5
            strained = []
            for sign in (1, -1):
                m = np.eye(3)+sign*direction
                strained.append(model.evaluate(species, x@m, cell@m)[0])
            numerical[a,b] = numerical[b,a] = (strained[0]-strained[1])/2e-5/abs(np.linalg.det(cell))
        results.append({"validation_index": num, "max_directional_FD_eV_A": max(fd),
                        "net_force_max_eV_A": abs(f.sum(0)).max(), "rotation_permutation_E_abs_eV": abs(er-energy),
                        "rotation_permutation_F_max_eV_A": abs(fr-f[order]@rotation).max(),
                        "rotation_permutation_stress_max_eV_A3": abs(sr-rotation.T@sigma@rotation).max(),
                        "strain_FD_stress_max_eV_A3": abs(numerical-sigma).max()})
    return results


def main(args):
    folder = Path(__file__).resolve().parent
    model_path = folder/"water172.npz"
    model = WaterDictionary(model_path)
    root = args.checkout
    data = root/".tmp_o/ws_hub/water_data"
    paths = {"validation": data/"valid.xyz", "teacher_test": data/"teacher-test.xyz",
             "fresh_96637": root/".tmp_o/design_local/fresh/fresh96637.xyz", "close": data/"close_test.xyz"}
    result = {"checkpoint_sha256": sha(model_path), "training_file_sha256": sha(data/"train_aug.xyz")}
    for name, file in paths.items():
        result[name] = measure(model, file)
        print(name, result[name], flush=True)
    result["conservation_checks"] = conservation(model, paths["validation"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
