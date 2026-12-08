import hashlib
import json
import re
import statistics
import struct
from pathlib import Path

root=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def fields(line):
    return dict(word.split("=",1) for word in line.split()[1:])
result={"gather":{},"md":{}}
for log in sorted(root.glob("valid_*x*x*.log")):
    lines=log.read_text().splitlines()
    if not any(s.startswith("TIME ") for s in lines):continue
    counts=fields(next(s for s in lines if s.startswith("LAYOUT ")))
    timing={}
    for row in map(fields,(s for s in lines if s.startswith("TIME "))):
        timing.setdefault(row["kernel"],[]).append(float(row["ns_atom"]))
    parity=list(map(fields,(s for s in lines if s.startswith("PARITY "))))
    result["gather"][log.stem]={"counts":{k:float(v) for k,v in counts.items()},"time_ns_per_atom":timing,
        "median":{k:statistics.median(v) for k,v in timing.items()},
        "max_absolute_channel_difference":max(float(p["max"]) for p in parity),
        "max_relative_rms_channel_difference":max(float(p["relative"]) for p in parity),
        "log_sha256":sha(log)}
for log in sorted(root.glob("md_*.log")):
    lines=log.read_text().splitlines()
    row=next((s for s in lines if s.startswith("RESULT_WS_MD ")),None)
    if row:
        r=json.loads(row.split(" ",1)[1])
        verify=next((s for s in lines if s.startswith("MOLECULE_MD ")),None)
        if verify:r["block_verification"]=fields(verify)
        r["log_sha256"]=sha(log)
        result["md"][log.stem]=r
for version in ("","combo_"):
    for target,stock in ((1,2),(3,4)):
        pa,pb=[root/f"{version}step0_{k}.f32" for k in (target,stock)]
        if pa.exists() and pb.exists():
            ba,bb=pa.read_bytes(),pb.read_bytes()
            assert len(ba)==len(bb) and len(ba)%4==0
            err=[a[0]-b[0] for a,b in zip(struct.iter_unpack("f",ba),struct.iter_unpack("f",bb))]
            result.setdefault("step0_mixed_precision_force",{})[version+str(target)]={
                "components":len(err),"rms_mev_per_angstrom":1000*(sum(v*v for v in err)/len(err))**0.5,
                "max_mev_per_angstrom":1000*max(map(abs,err))}
for log in sorted(root.glob("same_list_*.log")):
    s=next((s for s in log.read_text().splitlines() if s.startswith("MOLECULE_SAME_LIST ")),None)
    if s:
        result.setdefault("same_list_cartesian_forces",{})[log.stem]={k:float(v) for k,v in fields(s).items()}
for prefix in ("md_timing","md_combo_timing"):
    keys=[f"{prefix}_{i}" for i in range(1,5)]
    if all(k in result["md"] for k in keys):
        a,b,c,d=[result["md"][k] for k in keys]
        result.setdefault("timing_means",{})[prefix]={
            k:{"reference":(a[k]+d[k])/2,"blocks":(b[k]+c[k])/2}
            for k in ("whole_md_ns","force_skin_ns","reb_amort_ns","n_outer","n_l2","dE_mev_pa")}
print(json.dumps(result,indent=2))
