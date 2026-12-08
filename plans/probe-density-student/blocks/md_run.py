import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
repo=root.parent.parent
mode=sys.argv[1]
assert mode in ("verify","timing","combo_verify","combo_timing")
verify=mode.endswith("verify")
combo=mode.startswith("combo")
purpose=f"Water molecule-block actual graph MD {mode}"
if len(sys.argv)==2:
    sys.exit(subprocess.run([sys.executable,"/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py","run",
                             "--purpose",purpose,"--wait-minutes","180","--","timeout","150",
                             sys.executable,__file__,mode,"--reserved"]).returncode)
assert sys.argv[2:]==["--reserved"]
marker=Path(os.environ.get("FASTMACE_LOCAL_GPU_MARKER","~/.fastmace-local-gpu")).expanduser()/"holder.json"
holder=json.loads(marker.read_text())
assert holder["purpose"]==purpose
pid=os.getpid()
while pid>1 and pid!=holder["pid"]:
    pid=int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[1])
assert pid==holder["pid"]
water=root.parent/"ws_hub/water_data/valid.xyz"
if not (root/"valid_0.xyz").exists():
    with water.open() as fp:
        for i in range(21):
            s=fp.readline(); content=s+"".join(fp.readline() for k in range(int(s)+1))
            if i in (0,20): (root/f"valid_{i}.xyz").write_text(content)
exe=next(root/name for name in (("bench_combo_current","bench_combo") if combo else ("bench_md_v2","bench_md","bench_fast")) if (root/name).exists())
cases=[(1,20,"2,2,2"),(0,20,"2,2,2"),(1,0,"4,4,4"),(0,0,"4,4,4")] if verify else [
       (0,0,"8,8,8"),(1,0,"8,8,8"),(1,0,"8,8,8"),(0,0,"8,8,8")]
for k,(blocks,frame,tiles) in enumerate(cases,1):
    log=root/f"md_{mode}_{k}.log"
    env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_LITE="1",LOUPT_WS_DG="2",LOUPT_WS_MD="1",
             LOUPT_WS_MD_PART="2",LOUPT_WS_MD_GRAPH="1",LOUPT_WS_MD_STEPS="300",LOUPT_WS_MD_WARM="30",
             LOUPT_WS_MD_TEMP="300",LOUPT_WS_MD_DT="1.0",LOUPT_WS_MD_SKIN="2.50",
             LOUPT_WS_MD_L2SKIN="0.85",LOUPT_WS_MD_L1SKIN="0.40",
             LOUPT_MOL_BLOCKS=str(blocks),LOUPT_MOL_VERIFY=str(int(verify)))
    if verify:env["LOUPT_MOL_STEP0_FILE"]=str(root/f"{'combo_' if combo else ''}step0_{k}.f32")
    weight=repo/"plans/bond-student/weights/water_s23n05w_original.loupt"
    if combo:
        weight=repo/"plans/bond-student/weights/water_radial4_calibrated_table.loupt"
        env["LOUPT_WS_RANK4"]=str(weight.with_name("water_radial4_basis.txt"))
        env["LOUPT_WS_CACHE_REPORT"]="1"
    with log.open("w") as out:
        print(f"PRIVATE_EXECUTABLE {exe.name}",file=out,flush=True)
        proc=subprocess.run([str(exe),"--train",str(root/f"valid_{frame}.xyz"),"--load",
                        str(weight),
                        "--bench",tiles,"--bench-steps","5"],env=env,stdout=out,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(log.read_text()[-2500:]);sys.exit(1)
    lines=log.read_text().splitlines()
    print(log.name,next(line for line in lines if line.startswith("RESULT_WS_MD")),flush=True)
    if blocks:
        print(next(line for line in lines if line.startswith("MOLECULE_MD")),flush=True)
