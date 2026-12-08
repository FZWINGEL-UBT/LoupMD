"""Build the water anchor, calibrated table control, and exact-cache engine from source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[2]
RADIAL_PATCH = REPO / "plans/bond-student/diagnostics/radial-engine/radial-engine.patch"
FWD = "_ZN5loupt2ws19ws_launch_l1_fwd_r1ERKNS0_11WsLaunchCtxE"
REV = "_ZN5loupt2ws15ws_launch_l1_dgERKNS0_11WsLaunchCtxE"

def object_key(nvcc_version, src, flags):
    digest = hashlib.sha256(nvcc_version)
    digest.update("\0".join(flags).encode())
    base = src.parent.parent
    inputs = [p for p in base.rglob("*") if p.is_file() and (p.suffix in {".hpp",".cuh"} or p==src)]
    for path in sorted(inputs):
        digest.update(str(path.relative_to(base)).encode()+b"\0"+path.read_bytes())
    return digest.hexdigest()


def build(args):
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    flags = ["-O3","-std=c++17",f"-arch={args.arch}","-DLOUPT_WS_USE_E4=1"]
    version=subprocess.check_output([args.nvcc,"--version"])
    if args.cache:
        args.cache.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="water-replay-build-") as temp:
        temp = Path(temp)
        stock = temp/"stock/src/train/loupt"
        stock.mkdir(parents=True)
        for path in (REPO/"src/train/loupt").iterdir():
            if path.suffix in {".cu",".cuh",".hpp"}:
                (stock/path.name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
        lrsk = stock.parent/"lrsk"
        lrsk.mkdir()
        name = "lrsk_full_soap.cuh"
        (lrsk/name).write_bytes((REPO/"src/train/lrsk"/name).read_bytes().replace(b"\r\n",b"\n"))
        revision=json.loads((PACKAGE/"source_revision.json").read_text())
        def matches_snapshot(version):
            return all(hashlib.sha256((temp/"stock"/p).read_bytes()).hexdigest()==v[version]
                       for p,v in revision["base"].items())
        if not matches_snapshot("measured"):
            if not matches_snapshot("clean"):
                for path in revision["base"]:
                    raw=subprocess.check_output(["git","show",revision["commit"]+":"+path],cwd=REPO)
                    (temp/"stock"/path).write_bytes(raw.replace(b"\r\n",b"\n"))
            subprocess.run(["patch","--batch","--forward","-p1","-i",str(PACKAGE/"measured-base.patch")],
                           cwd=temp/"stock",check=True)
            if not matches_snapshot("measured"):
                raise ValueError("Measured baseline source hash mismatch")
        radial = temp/"radial/src/train/loupt"
        shutil.copytree(temp/"stock",temp/"radial")
        subprocess.run(["patch","--batch","--forward","-p1","-i",str(RADIAL_PATCH)],cwd=temp/"radial",check=True)
        subprocess.run(["patch","--batch","--forward","-p1","-i",str(PACKAGE/"allocation.patch")],
                       cwd=temp/"radial",check=True)
        compressed = temp/"replay/src/train/loupt"
        compressed.mkdir(parents=True)
        for name in ("loupt_ws.cuh","loupt_ws_tc.cuh"):
            shutil.copyfile(radial/name,compressed/name)
        shutil.copyfile(PACKAGE/"replay.cu",compressed/"replay.cu")
        subprocess.run(["patch","--batch","--forward","-p1","-i",str(PACKAGE/"replay.patch")],
                       cwd=temp/"replay",check=True)
        replay_defines=["-DLOUPT_WS_PART=2","-Xptxas=-v"]
        if args.packed_bits:
            sys.path.insert(0,str(PACKAGE.parent))
            from packed_replay import main as generate_packed
            packed = temp/"packed/src/train/loupt"
            generate_packed(compressed,packed,args.packed_bits)
            compressed=packed
            replay_defines.append(f"-DLOUPT_REPLAY_BITS={args.packed_bits}")
        units=[("main",radial/"loupt.cu",["-DLOUPT_NO_TC","-DLOUPT_ENABLE_WS","-DLOUPT_WS_SPLIT"])]
        for p in range(7):
            part = ["-DLOUPT_WS_SPLIT",f"-DLOUPT_WS_PART={p}"]
            units.append((f"p{p}",stock/"loupt_ws_part.cu",part))
            if p==2:
                units.append(("p2_table",radial/"loupt_ws_part.cu",part))
        units.append(("replay",compressed/"replay.cu",replay_defines))

        def compile_one(unit):
            name,src,opts=unit
            compile_flags=[*flags,*opts,"--split-compile=2"]
            target=temp/(name+".o")
            cached=args.cache/(object_key(version,src,compile_flags)+".o") if args.cache else None
            if cached and cached.is_file():
                shutil.copyfile(cached,target)
                print("Reused",name,flush=True)
                return
            print("Compiling",name,flush=True)
            with (dest/(name+".log")).open("w") as log:
                subprocess.run([args.nvcc,*compile_flags,"-c",src,"-o",target],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            if cached:
                with tempfile.NamedTemporaryFile(dir=args.cache,delete=False) as staged:
                    with target.open("rb") as obj:
                        shutil.copyfileobj(obj,staged)
                os.replace(staged.name,cached)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(compile_one,units))
        for binary,part2 in [("stock_probe","p2"),("rank4_ws","p2_table"),("replay","p2_table")]:
            objects=[temp/(n+".o") for n in ["main","p0","p1",part2,"p3","p4","p5","p6"]]
            opts=[]
            if binary=="replay":
                objects.insert(0,temp/"replay.o")
                opts=["-Xlinker","--wrap="+FWD,"-Xlinker","--wrap="+REV]
            subprocess.run([args.nvcc,f"-arch={args.arch}",*objects,*opts,"-lcublas","-o",dest/binary],check=True)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [dest/"stock_probe",dest/"rank4_ws",dest/"replay",PACKAGE/"replay.cu",PACKAGE/"replay.patch",
             PACKAGE/"allocation.patch",RADIAL_PATCH]}
    if args.packed_bits:
        hashes["packed_replay.py"]=hashlib.sha256((PACKAGE.parent/"packed_replay.py").read_bytes()).hexdigest()
    (dest/"build.json").write_text(json.dumps({"nvcc":version.decode(),"arch":args.arch,
                                  "cache_bits":args.packed_bits or 32,"sha256":hashes},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True,help="New build directory")
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--arch",default="sm_120")
    cli.add_argument("--packed-bits",type=int,choices=(8,12,16),help="Use a packed approximation. The default saves both DG2 input halves.")
    cli.add_argument("--cache",type=Path,help="Shared source-, flag-, and compiler-keyed CUDA object directory.")
    cli.add_argument("--nvcc",default=os.environ.get("NVCC","/usr/local/cuda/bin/nvcc"))
    args=cli.parse_args()
    if args.jobs<1:
        cli.error("--jobs must be positive")
    build(args)
