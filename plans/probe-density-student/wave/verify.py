"""Compare Wave15 stock and FP16 replay forces, or repeat the pilot's A–B–B–A whole-MD block."""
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

WAVE = Path(__file__).resolve().parent
REPO = WAVE.parents[2]
sys.path.insert(0,str(REPO/"plans/bond-student/diagnostics/radial-engine"))
from compare import labelled_frames

WEIGHT = REPO/"plans/bond-student/weights/water_wave15_deployed_fit.loupt"


def run(args, tag, name, options, engine_args):
    binary = args.bin/("stock_probe" if tag=="stock" else "replay")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LOUPT_WS","LOUPT_RANK4"))}
    env.update(LOUPT_WS="1", LOUPT_WS_DG="2", LOUPT_WS_LITE="1", LOUPT_WS_CACHE_REPORT="1")
    env.update(options)
    path = args.out/(name+".log")
    with path.open("x") as stream:
        subprocess.run([binary.resolve(),"--train",args.xyz.resolve(),"--load",WEIGHT,*engine_args],
                       stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
    log = path.read_text()
    if tag=="fp16" and any("WAVE_INPUT_FP16 "+op+" NB8 DG2" not in log for op in ("forward","reverse")):
        raise RuntimeError(f"Missing Wave15 kernel dispatch in {path}")
    allocation = json.loads(next(line.split(" ",1)[1] for line in log.splitlines()
                                 if line.startswith("EXACT_CACHE_ALLOCATION ")))
    if allocation["replay"] or allocation["pq1_bytes"]+allocation["pq2_bytes"] != 512*allocation["padded_atoms"]:
        raise RuntimeError(f"Unexpected pilot bank allocation in {path}: {allocation}")
    return log


class Error:
    def __init__(self):
        self.squares, self.maximum, self.count = 0.0, 0.0, 0

    def add(self, predicted, reference):
        for a,b in zip(predicted,reference,strict=True):
            diff = (a-b)*1000
            if not math.isfinite(diff):
                raise ValueError("Nonfinite force or reference in packed Wave15 comparison")
            self.squares += diff*diff
            self.maximum = max(self.maximum,abs(diff))
            self.count += 1

    def result(self):
        return {"count":self.count,"force_RMSE_meV_A":math.sqrt(self.squares/self.count),
                "force_max_component_error_meV_A":self.maximum}


def compare(args):
    teacher = {tag:Error() for tag in ("stock","fp16")}
    deltas = Error()
    frames = []
    with tempfile.TemporaryDirectory() as temp:
        for index,(natoms,reference) in enumerate(labelled_frames(args.xyz)):
            if args.frames is not None and index not in args.frames:
                continue
            energies, forces = {}, {}
            for tag in teacher:
                dump = Path(temp)/f"{index}_{tag}.f64"
                run(args,tag,f"frame_{index}_{tag}",{"LOUPT_RANK4_FRAME":str(index),"LOUPT_RANK4_DUMP":str(dump)},
                    ["--bench","1,1,1","--bench-steps","0"])
                data = array.array("d")
                with dump.open("rb") as stream:
                    data.fromfile(stream,2+6*natoms)
                    if stream.read(1):
                        raise ValueError("Trailing frame bytes")
                energies[tag] = data[0]/natoms
                if not math.isfinite(energies[tag]):
                    raise ValueError(f"Nonfinite {tag} energy in frame {index}")
                forces[tag] = data[2:2+3*natoms]
                teacher[tag].add(forces[tag],reference)
            deltas.add(forces["fp16"],forces["stock"])
            frames.append({"frame":index,"atoms":natoms,"FP16_minus_stock_energy_meV_atom":
                           (energies["fp16"]-energies["stock"])*1000})
    if not frames:
        raise ValueError("No matching frames")
    if args.frames is not None and {row["frame"] for row in frames}!=set(args.frames):
        raise ValueError("Some requested frame indices were absent")
    return {"frames":frames,"vs_teacher":{tag:metric.result() for tag,metric in teacher.items()},
            "fp16_vs_stock":deltas.result()}


def timing(args):
    settings = {"DM":1,"MD":1,"MD_STEPS":300,"MD_WARM":30,"MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,
                "MD_LANES":4,"MD_PART":2,"MD_TEMP":300,"MD_SKIN":2.5,"MD_L2SKIN":0.85,"MD_L1SKIN":0.4}
    env = {"LOUPT_WS_"+key:str(value) for key,value in settings.items()}
    rows = []
    for i,tag in enumerate(("stock","fp16","fp16","stock")):
        name = f"md_{i}_{tag}"
        log = run(args,tag,name,env,["--bench","8,8,8","--bench-steps","0","--name",name])
        row = json.loads(next(line.split(" ",1)[1] for line in log.splitlines() if line.startswith("RESULT_WS_MD ")))
        if row["N"]!=331776 or row["steps"]!=300 or row["graph"]!=1:
            raise ValueError(f"Unexpected MD workload in {name}")
        rows.append({"tag":tag,**row})
    return {"settings":settings,"rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("compare","timing"))
    parser.add_argument("--bin",type=Path,required=True)
    parser.add_argument("--xyz",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--frames",nargs="+",type=int)
    args=parser.parse_args()
    if args.mode=="timing" and args.frames is not None:
        parser.error("--frames applies to compare")
    manifest = json.loads((args.bin/"build.json").read_text())
    if manifest.get("model")!="water_wave15_deployed_fit" or manifest["sha256"][WEIGHT.name]!=hashlib.sha256(WEIGHT.read_bytes()).hexdigest():
        raise ValueError("Wave15 binary and expected checkpoint identity are required")
    args.out.mkdir(parents=True,exist_ok=False)
    results = compare(args) if args.mode=="compare" else timing(args)
    files = (args.bin/"stock_probe",args.bin/"replay",args.xyz,WEIGHT)
    out = {"mode":args.mode,"results":results,"sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    (args.out/"result.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(results,indent=2))
