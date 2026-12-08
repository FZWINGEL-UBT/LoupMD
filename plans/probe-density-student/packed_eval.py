"""Screen low-precision angular states, measure whole MD, and score surviving states."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/".tmp_o/design_probe_density"
W = ROOT/"plans/bond-student/weights"
DATA = ROOT/".tmp_o/ws_hub/water_data"
sys.path.insert(0,str(ROOT/"plans/bond-student/diagnostics/radial-engine"))
from compare import labelled_frames


def run(tag, data, options, args, log, weights=None):
    env = dict(os.environ,LOUPT_WS="1",LOUPT_WS_LITE="1",LOUPT_WS_DG="2",
               LOUPT_WS_RANK4=str(W/"water_radial4_basis.txt"))
    env.update(options)
    if tag in ("stock","anchor"):
        binary = ROOT/".tmp_o/design_rank4/engine/rank4_ws"
    else:
        binary = ROOT/".tmp_o/design_dec5_exact/replay" if tag=="exact" else OUT/tag/"replay"
    if tag=="anchor":
        weights = W/"water_s23n05w_original.loupt"
    if weights is not None and weights.name=="water_s23n05w_original.loupt":
        env.pop("LOUPT_WS_RANK4",None)
    dump = subprocess.run([binary,"--train",data,"--load",weights or W/"water_radial4_calibrated_table.loupt",*args],
                          env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=140)
    log.write_text(dump.stdout)
    dump.check_returncode()
    prefix = "EXACT_INPUT_CACHE" if tag=="exact" else "PACKED_INPUT_"+tag.removeprefix("packed")
    if tag not in ("stock","anchor"):
        assert prefix+" forward" in dump.stdout and prefix+" reverse" in dump.stdout
    return dump.stdout


def score(tag,name,data,ids):
    total = np.zeros(2)
    for i,(n,target) in enumerate(labelled_frames(data)):
        if ids is not None and i not in ids:continue
        prefix = OUT/(tag+"_"+name+str(i))
        file = prefix.with_suffix(".bin")
        if not file.exists():
            run(tag,data,{"LOUPT_RANK4_FRAME":str(i),"LOUPT_RANK4_DUMP":str(file)},
                ["--bench","1,1,1","--bench-steps","0"],prefix.with_suffix(".log"))
        raw = np.fromfile(file,dtype="<f8")
        assert raw.size==2+6*n
        diff=raw[2:2+3*n]-np.array(target).reshape(-1)
        total += [diff@diff,3*n]
    return float(1000*np.sqrt(total[0]/total[1]))


def main():
    valid = DATA/"valid.xyz"
    screen = [0,5,11,17,23,29]
    result = {"screen_frames":screen,"screen":{},"md":[],"full":{}}
    for tag in ("exact","packed16","packed8"):
        result["screen"][tag] = score(tag,"valid",valid,screen)
        print("screen",tag,result["screen"][tag],flush=True)
    admitted = [k for k in ("packed16","packed8") if result["screen"][k]<=result["screen"]["exact"]+1.05]
    opts = {"LOUPT_WS_"+k:str(v) for k,v in {"DM":1,"MD":1,"MD_STEPS":300,"MD_WARM":30,
            "MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,"MD_LANES":4,"MD_PART":2,"MD_TEMP":300,
            "MD_SKIN":2.5,"MD_L2SKIN":.85,"MD_L1SKIN":.4}.items()}
    tags = ["exact",*admitted]
    for i,tag in enumerate(tags+tags[::-1]):
        label = "precision_md_"+str(i)+"_"+tag
        log = run(tag,valid,opts,["--bench","8,8,8","--bench-steps","0","--name",label],OUT/(label+".log"))
        record = json.loads(next(z for z in log.splitlines() if z.startswith("RESULT_WS_MD ")).split(" ",1)[1])
        assert record["steps"]==300 and record["N"]==331776
        result["md"].append({"tag":tag,**record})
        print("md",tag,record["whole_md_ns"],flush=True)
    for tag in admitted:
        result["full"][tag] = {}
        for split,path in (("valid",valid),("test",DATA/"teacher-test.xyz"),
                            ("fresh",ROOT/".tmp_o/design_local/fresh/fresh96637.xyz"),
                            ("close",DATA/"close_test.xyz")):
            result["full"][tag][split] = score(tag,split,path,None)
            print("full",tag,split,result["full"][tag][split],flush=True)
    (OUT/"precision.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
