"""Compare the compact DG2 engine directly with teacher labels and an equivalent dense model."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


def labelled_frames(path):
    with path.open() as stream:
        while raw := stream.readline():
            count = int(raw)
            header = stream.readline()
            fields = re.search(r"Properties=(\S+)", header)[1].split(":")
            offset = 0
            for name, width in zip(fields[::3], fields[2::3]):
                if name == "REF_forces" and width == "3":
                    break
                offset += int(width)
            else:
                raise ValueError(f"{path} requires a three-component REF_forces property")
            forces = []
            for _ in range(count):
                forces.extend(float(v) for v in stream.readline().split()[offset:offset + 3])
            yield count, forces


def predict(engine, xyz, weights, basis, index, n, dump):
    env = dict(os.environ, LOUPT_WS="1", LOUPT_WS_LITE="1", LOUPT_WS_DG="2",
               LOUPT_RANK4_DUMP=str(dump), LOUPT_RANK4_FRAME=str(index))
    env.pop("LOUPT_WS_RANK4", None)
    if basis:
        env["LOUPT_WS_RANK4"] = str(basis.resolve())
    command = [str(engine.resolve()), "--train", str(xyz.resolve()), "--load", str(weights.resolve()),
               "--bench", "1,1,1", "--bench-steps", "0"]
    run = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout)
    arr = array.array("d")
    with dump.open("rb") as f:
        arr.fromfile(f, 2 + 6*n)
        if f.read(1):
            raise ValueError("Unexpected trailing force probe data")
    return arr[:2], arr[2:2+3*n], arr[2+3*n:]


def compare(args):
    stats = {}
    def add(key, a, b):
        error = [x-y for x, y in zip(a, b, strict=True)]
        state = stats.setdefault(key, [0, 0., 0.])
        state[0] += len(error)
        state[1] += sum(x*x for x in error)
        state[2] = max(state[2], max(map(abs, error)))

    collected = []
    energies = []
    selected = None if args.frames is None else set(args.frames)
    with tempfile.TemporaryDirectory(prefix="rank4-parity-") as temp:
        for idx, (n, labels) in enumerate(labelled_frames(args.xyz)):
            if selected is not None and idx not in selected:
                continue
            dump = Path(temp) / "force.f64"
            en, compact, _ = predict(args.engine, args.xyz, args.weights, args.basis, idx, n, dump)
            ref_en, dense, native = predict(args.control_engine, args.xyz, args.control_weights, None,
                                             idx, n, dump)
            add("compact_vs_dense_DG2_force", compact, dense)
            add("compact_vs_dense_FP32_force", compact, native)
            add("dense_DG2_vs_dense_FP32_force", dense, native)
            add("compact_DG2_vs_teacher_force", compact, labels)
            add("dense_DG2_vs_teacher_force", dense, labels)
            add("dense_FP32_vs_teacher_force", native, labels)
            add("compact_vs_dense_DG2_energy_per_atom", [en[0]/n], [ref_en[0]/n])
            add("compact_vs_dense_FP32_energy_per_atom", [en[0]/n], [ref_en[1]/n])
            collected.append(idx)
            energies.append({"frame": idx, "compact_table_DG2": en[0], "dense_DG2": ref_en[0],
                             "dense_FP32": ref_en[1], "compact_ordinary_basis_FP32": en[1]})
    if not collected or (selected is not None and set(collected) != selected):
        raise ValueError("Requested frame indices must exist in the labelled input file")
    paths = [args.weights, args.basis, args.control_weights, args.xyz]
    metrics = {k: {"rms": 1000*math.sqrt(s/n), "max_abs": 1000*m} for k, (n,s,m) in stats.items()}
    result = {"frame_indices": collected, "force_units": "meV/angstrom", "energy_units": "meV/atom",
              "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "frame_energies_eV": energies, "metrics": metrics}
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ["engine", "weights", "basis", "control-engine", "control-weights", "xyz", "out"]:
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--frames", type=int, nargs="+")
    compare(cli.parse_args())
