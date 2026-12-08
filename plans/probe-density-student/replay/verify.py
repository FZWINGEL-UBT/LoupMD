"""Verify exact-cache water predictions, compare whole MD, or check memory access."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[2]
WEIGHTS = REPO / "plans/bond-student/weights"
sys.path.insert(0, str(REPO / "plans/bond-student/diagnostics/radial-engine"))
from compare import labelled_frames


def paths(args, model):
    if model == "anchor":
        return args.bin / "stock_probe", WEIGHTS / "water_s23n05w_original.loupt", None
    binary = "replay" if model == "replay" else "rank4_ws"
    return args.bin / binary, WEIGHTS / "water_radial4_calibrated_table.loupt", WEIGHTS / "water_radial4_basis.txt"


def run(args, model, name, extra, env_vars, prefix=()):
    engine, weights, basis = paths(args, model)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LOUPT_WS","LOUPT_RANK4"))}
    env.update(LOUPT_WS="1", LOUPT_WS_LITE="1", LOUPT_WS_DG="2", LOUPT_WS_CACHE_REPORT="1")
    if basis is not None:
        env["LOUPT_WS_RANK4"] = str(basis.resolve())
    env.update(env_vars)
    cmd = [*prefix, str(engine.resolve()), "--train", str(args.xyz.resolve()), "--load", str(weights.resolve()), *extra]
    log = args.out / (name+".log")
    with log.open("x") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    data = log.read_text()
    if model == "replay":
        marker_prefix = "EXACT_INPUT_CACHE" if args.bits == 32 else f"PACKED_INPUT_{args.bits}"
        for marker in ("forward","reverse"):
            if f"{marker_prefix} {marker} NB4 DG2" not in data:
                raise RuntimeError(f"Missing replay {marker} dispatch in {log}")
    marker = "EXACT_CACHE_ALLOCATION "
    allocation = json.loads(next(l[len(marker):] for l in data.splitlines() if l.startswith(marker)))
    stride = 8*args.bits if model == "replay" else 512
    expected = stride * allocation["padded_atoms"]
    if allocation["replay"] != int(model == "replay") or allocation["pq1_bytes"]+allocation["pq2_bytes"] != expected:
        raise RuntimeError(f"Unexpected cache allocation {allocation}")
    return data


class Difference:
    def __init__(self):
        self.n = 0
        self.total = 0.
        self.maximum = 0.
        self.equal = 0

    def add(self, a, b):
        for x,y in zip(a,b,strict=True):
            d = 1000*(x-y)
            if not math.isfinite(d):
                raise ValueError("Nonfinite prediction difference")
            self.n += 1
            self.total += d*d
            self.maximum = max(self.maximum,abs(d))
            self.equal += (x==y)

    def metrics(self):
        return {"rms":math.sqrt(self.total/self.n), "max_abs":self.maximum,
                "count":self.n, "exact_matches":self.equal}


def compare_predictions(args):
    pair, energy, erepeat, frepeat = Difference(), Difference(), Difference(), Difference()
    truth = {key:Difference() for key in ("stock","replay","anchor")}
    count = 0
    per_frame = []
    with tempfile.TemporaryDirectory() as temp:
        dump = Path(temp)/"frame.f64"
        for index,(n,labels) in enumerate(labelled_frames(args.xyz)):
            if args.frames is not None and index not in args.frames:
                continue
            count += 1
            energies, forces = {}, {}
            models = ["stock","replay","anchor","repeat"]
            for model in models:
                env = {"LOUPT_RANK4_FRAME":str(index), "LOUPT_RANK4_DUMP":str(dump)}
                run(args, "stock" if model=="repeat" else model, f"frame_{index}_{model}",
                    ["--bench","1,1,1","--bench-steps","0"],env)
                a = array.array("d")
                with dump.open("rb") as f:
                    a.fromfile(f,2+6*n)
                    if f.read(1):
                        raise ValueError("Unexpected trailing frame bytes")
                energies[model],forces[model] = a[0]/n,a[2:2+3*n]
            pair.add(forces["replay"],forces["stock"])
            energy.add([energies["replay"]],[energies["stock"]])
            erepeat.add([energies["repeat"]],[energies["stock"]])
            frepeat.add(forces["repeat"],forces["stock"])
            per_frame.append({"index":index,"atoms":n,"energy_eV":{m:e*n for m,e in energies.items()}})
            for model,tracker in truth.items():
                tracker.add(forces[model],labels)
    if not count:
        raise ValueError("No matching frames")
    return {"frames":count, "atoms":pair.n//3, "force_meV_A_replay_vs_stock":pair.metrics(),
            "force_meV_A_vs_teacher":{m:t.metrics() for m,t in truth.items()},
            "energy_meV_atom_replay_vs_stock":energy.metrics(),
            "energy_meV_atom_stock_repeat":erepeat.metrics(),"force_meV_A_stock_repeat":frepeat.metrics(),
            "per_frame":per_frame}


def timing(args):
    order = args.order.split(",")
    cfg = {"DM":1,"MD":1,"MD_STEPS":300,"MD_WARM":30,"MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,
           "MD_LANES":4,"MD_PART":2,"MD_TEMP":300,"MD_SKIN":2.5,"MD_L2SKIN":0.85,"MD_L1SKIN":0.4}
    env = {"LOUPT_WS_"+k:str(v) for k,v in cfg.items()}
    rows = []
    for i,model in enumerate(order):
        if model not in ("anchor","replay","stock"):
            raise ValueError(f"Unknown model {model}")
        tag = f"md_{i}_{model}"
        log = run(args,model,tag,["--bench","8,8,8","--bench-steps","0","--name",tag],env)
        row = json.loads(next(l for l in log.splitlines() if l.startswith("RESULT_WS_MD ")).split(" ",1)[1])
        row["cache_allocation"] = json.loads(next(l for l in log.splitlines() if l.startswith("EXACT_CACHE_ALLOCATION ")).split(" ",1)[1])
        assert row["N"]==331776 and row["steps"]==300 and row["graph"]==1
        rows.append(row)
        print(tag,row["whole_md_ns"],flush=True)
    return {"order":order,"rows":rows}


def memcheck(args):
    with tempfile.TemporaryDirectory() as temp:
        env = {"LOUPT_RANK4_FRAME":"0","LOUPT_RANK4_DUMP":str(Path(temp)/"forces.f64")}
        prefix = (str(args.sanitizer),"--tool","memcheck","--error-exitcode","93")
        log = run(args,"replay","memcheck",["--bench","1,1,1","--bench-steps","0"],env,prefix)
    if "ERROR SUMMARY: 0 errors" not in log:
        raise RuntimeError("Missing successful Compute Sanitizer result")
    return {"frame_index":0,"errors":0}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("compare","timing","memcheck"))
    cli.add_argument("--bin",type=Path,required=True,help="Directory containing stock_probe, rank4_ws, and replay")
    cli.add_argument("--xyz",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True,help="New output directory")
    cli.add_argument("--frames",nargs="+",type=int)
    cli.add_argument("--order",default="anchor,stock,replay,replay,stock,anchor")
    cli.add_argument("--sanitizer",type=Path,default=Path("/usr/local/cuda/bin/compute-sanitizer"))
    args = cli.parse_args()
    build = json.loads((args.bin/"build.json").read_text())
    args.bits = build.get("cache_bits",32)
    args.out.mkdir(parents=True,exist_ok=False)
    result = {"mode":args.mode,"results":{"compare":compare_predictions,"timing":timing,"memcheck":memcheck}[args.mode](args)}
    files = {path for m in ("stock","anchor","replay") for path in paths(args,m) if path is not None}
    files.add(args.xyz)
    result["sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["results"]),flush=True)
