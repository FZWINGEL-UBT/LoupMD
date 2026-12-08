"""Stage the experiment and two original validation frames in a clean local work directory."""
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

source=Path(__file__).resolve().parent
repo=source.parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,default=repo/".tmp_o/design_dec5_blocks_repro")
args=parser.parse_args()
out=args.out.resolve()
if out.parent!=repo/".tmp_o":
    parser.error("Choose a new directory directly under the checkout's .tmp_o directory.")
out.mkdir(parents=True,exist_ok=False)
measured=out/"measured"
train=measured/"src/train"
(train/"loupt").mkdir(parents=True)
(train/"lrsk").mkdir()
for path in (repo/"src/train/loupt").iterdir():
    if path.suffix in {".cu",".cuh",".hpp"}:
        (train/"loupt"/path.name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
soap="lrsk_full_soap.cuh"
(train/"lrsk"/soap).write_bytes((repo/"src/train/lrsk"/soap).read_bytes().replace(b"\r\n",b"\n"))
replay=source.parent/"replay"
rev=json.loads((replay/"source_revision.json").read_text())
def matches(tag):
    return all(hashlib.sha256((measured/p).read_bytes()).hexdigest()==v[tag] for p,v in rev["base"].items())
if not matches("measured"):
    if not matches("clean"):
        for path in rev["base"]:
            raw=subprocess.check_output(["git","show",rev["commit"]+":"+path],cwd=repo)
            (measured/path).write_bytes(raw.replace(b"\r\n",b"\n"))
    subprocess.run(["patch","--batch","--forward","-p1","-i",str(replay/"measured-base.patch")],cwd=measured,check=True)
    if not matches("measured"): raise RuntimeError("Measured water engine source hash mismatch")
for name in ("blocks.cu","md_impl.cu","build.sh","build_md.sh","build_combo.sh","prepare_md.py","run.py","md_run.py","direct.py","summarize.py"):
    shutil.copyfile(source/name,out/name)
for frame in (0,20):
    with gzip.open(source/f"valid_{frame}.xyz.gz","rb") as fp:
        (out/f"valid_{frame}.xyz").write_bytes(fp.read())
print(out)
