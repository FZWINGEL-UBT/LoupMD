"""Compare full physical forces against the stock gather using the same skinned CSR in one process."""
from pathlib import Path
import os
import subprocess
import sys

root=Path(__file__).resolve().parent
repo=root.parent.parent
purpose="Identical-neighbor water full-force validation for original and calibrated replay models"
if len(sys.argv)==1:
    raise SystemExit(subprocess.run([sys.executable,"/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py","run",
        "--purpose",purpose,"--wait-minutes","180","--","timeout","90",sys.executable,__file__,"--reserved"]).returncode)
assert sys.argv[1:]==["--reserved"]
import json
marker=Path(os.environ.get("FASTMACE_LOCAL_GPU_MARKER","~/.fastmace-local-gpu")).expanduser()/"holder.json"
gate=json.loads(marker.read_text())
assert gate["purpose"]==purpose
pid=os.getpid()
while pid>1 and pid!=gate["pid"]:pid=int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[1])
assert pid==gate["pid"]
for version in ("base","combo"):
    names=("bench_direct_combo","bench_combo") if version=="combo" else ("bench_direct","bench_md")
    exe=next(root/n for n in names if (root/n).exists())
    for frame,tiles in ((0,"4,4,4"),(20,"2,2,2")):
        weights=repo/"plans/bond-student/weights"
        model=weights/("water_radial4_calibrated_table.loupt" if version=="combo" else "water_s23n05w_original.loupt")
        env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_LITE="1",LOUPT_WS_DG="2",LOUPT_WS_MD="1",
                 LOUPT_WS_MD_PART="2",LOUPT_WS_MD_GRAPH="1",LOUPT_WS_MD_STEPS="10",LOUPT_WS_MD_WARM="1",
                 LOUPT_WS_MD_SKIN="2.50",LOUPT_WS_MD_L2SKIN="0.85",LOUPT_WS_MD_L1SKIN="0.40",
                 LOUPT_MOL_BLOCKS="1",LOUPT_MOL_VERIFY="1",LOUPT_MOL_DIRECT="1")
        if version=="combo":env["LOUPT_WS_RANK4"]=str(weights/"water_radial4_basis.txt")
        log=root/f"same_list_{version}_{frame}.log"
        with log.open("w") as stream:
            subprocess.run([str(exe),"--train",str(root/f"valid_{frame}.xyz"),"--load",str(model),"--bench",tiles,
                            "--bench-steps","2"],stdout=stream,stderr=subprocess.STDOUT,check=True,env=env)
        print(log.name,next(s for s in log.read_text().splitlines() if s.startswith("MOLECULE_SAME_LIST ")),flush=True)
