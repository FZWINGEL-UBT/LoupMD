"""Export the deployed and native forces for a prespecified stratified training sample."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import numpy as np

repo=Path(__file__).resolve().parents[4]
lab=repo/".tmp_o/design_local"
tmp=lab.parent
out=Path(os.environ.get("LOUPT_DEPLOYED_WORK",lab/"dgfit"))
out.mkdir(exist_ok=True)
source=tmp/"ws_hub/water_data/train_aug.xyz"
ckpt=repo/"plans/bond-student/weights/water_wave15_original.loupt"
rows=[]
with source.open("rb") as f:
    while line:=f.readline():
        n=int(line)
        head=f.readline()
        group=re.search(rb' regime=(\w+)',head)[1].decode()
        fid=re.search(rb' frame_id=([^ ]+)',head)[1].decode()
        rows.append((group,fid,line+head+b"".join(f.readline() for _ in range(n))))
selected=[]
for group,number in [("target",28),("hot",12),("close",8)]:
    ids=[i for i,row in enumerate(rows) if row[0]==group]
    selected.extend(ids[j] for j in np.linspace(0,len(ids)-1,number,dtype=int))
path=out/"train48.xyz"
selected_data=b"".join(rows[i][2] for i in selected)
probe=Path(os.environ.get("LOUPT_DEPLOYED_PROBE",tmp/"design_rank4/engine/stock_probe"))
manifest=out/"source.json"
identity=dict(sample_sha256=hashlib.sha256(selected_data).hexdigest(),
              checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
              probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())
if manifest.exists() and json.loads(manifest.read_text())!=identity:
    raise ValueError("This output folder contains a different model, probe or training sample")
manifest.write_text(json.dumps(identity,indent=2))
path.write_bytes(selected_data)
(out/"selection.json").write_text(json.dumps([[i,rows[i][0],rows[i][1]] for i in selected],indent=2))
for j in range(len(selected)):
    dump=out/f"{j:02}.f64"
    if dump.exists() and dump.stat().st_size==8*(2+6*648):
        continue
    env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_DG="2",LOUPT_WS_LITE="1",
             LOUPT_RANK4_DUMP=str(dump),LOUPT_RANK4_FRAME=str(j))
    run=subprocess.run([str(probe),"--train",str(path),
                       "--load",str(ckpt),"--bench","1,1,1","--bench-steps","0"],
                       env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
    if run.returncode or not dump.is_file() or dump.stat().st_size!=8*(2+6*648):
        raise RuntimeError(run.stdout[-2800:])
print("Verified",len(selected),"deployed training force exports",flush=True)
