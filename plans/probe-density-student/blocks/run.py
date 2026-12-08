import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
repo = root.parent.parent
purpose = "Benchmark exact molecule-block vs deployed atom gather on saved water model"
if len(sys.argv) == 1:
    sys.exit(subprocess.run([sys.executable, "/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py", "run",
                             "--purpose", purpose, "--wait-minutes", "180", "--", "timeout", "110",
                             sys.executable, __file__, "--reserved"]).returncode)
assert sys.argv[1:] == ["--reserved"]
marker = Path(os.environ.get("FASTMACE_LOCAL_GPU_MARKER", "~/.fastmace-local-gpu")).expanduser()/"holder.json"
holder = json.loads(marker.read_text())
assert holder["purpose"] == purpose
pid = os.getpid()
while pid > 1 and pid != holder["pid"]:
    pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
assert pid == holder["pid"]

water = root.parent/"ws_hub/water_data/valid.xyz"
if not all((root/f"valid_{frame}.xyz").exists() for frame in (0,20)):
    with water.open() as stream:
        for i in range(21):
            raw=stream.readline()
            frame=raw+"".join(stream.readline() for _ in range(int(raw)+1))
            if i in (0,20): (root/f"valid_{i}.xyz").write_text(frame)
for frame, tiles in [(20, "1,1,1"), (0, "4,4,4"), (0, "8,8,8")]:
    path=root/f"valid_{frame}.xyz"
    log=root/f"valid_{frame}_{tiles.replace(',','x')}.log"
    env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_LITE="1",LOUPT_WS_DG="2")
    with log.open("w") as out:
        subprocess.run([str(root/"bench"), "--train", str(path), "--load",
                        str(repo/"plans/bond-student/weights/water_s23n05w_original.loupt"),
                        "--bench",tiles,"--bench-steps","1"],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    if "kernel=stock" not in log.read_text():
        raise RuntimeError(f"Native gather hook was not reached, see {log}")
    print(log.name, next(s for s in log.read_text().splitlines() if s.startswith("LAYOUT")),flush=True)
