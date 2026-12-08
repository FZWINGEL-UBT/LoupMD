"""Build Wave15 NB8 FP16 replay using the versioned WS baseline and table-engine source."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

WAVE = Path(__file__).resolve().parent
REPLAY = WAVE.parent/"replay"
ROOT = WAVE.parents[2]
RADIAL = ROOT/"plans/bond-student/diagnostics/radial-engine/radial-engine.patch"
WEIGHT = ROOT/"plans/bond-student/weights/water_wave15_deployed_fit.loupt"
PILOT_HEADERS = {"loupt_ws_tc.cuh": "fd7500e89327fb6813eec48ab96980a8c6ef525f9af2acb2d86459a5a4d89550",
                 "loupt_ws.cuh": "7e4d0ca1a2e0a247bb1a0089a6e3ce865ce55106673a594ef56aa4f5ad308423"}
WRAPPER_HASH = "1b577124ef1ac0e91c764595bf324df2eba307d57b8698e4f5c633a1ec403084"


def normalized(path):
    return path.read_bytes().replace(b"\r\n",b"\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_headers(work, delta):
    tree = work/"check/src/train/loupt"
    tree.mkdir(parents=True)
    for name in PILOT_HEADERS:
        (tree/name).write_bytes(normalized(ROOT/"src/train/loupt"/name))
    header_start = b"--- a/src/train/loupt/loupt_ws_tc.cuh\n"
    patch = normalized(RADIAL)
    radial_headers = patch[patch.index(header_start):]
    subprocess.run(["patch","--batch","--forward","-p1"], input=radial_headers+delta,
                   cwd=work/"check",check=True)
    hashes = {k:sha(normalized(tree/k)) for k in PILOT_HEADERS}
    if hashes != PILOT_HEADERS or sha(normalized(WAVE/"wave.cu")) != WRAPPER_HASH:
        raise ValueError(f"Staged headers or wrapper differ from the archived Wave15 sources: {hashes}")
    return hashes


def main(args):
    with tempfile.TemporaryDirectory(prefix="wave15-source-") as tmp:
        work = Path(tmp)
        delta = normalized(REPLAY/"replay.patch")+normalized(WAVE/"nb8.patch")
        hashes = validate_headers(work,delta)
        if args.check_sources:
            print(json.dumps(hashes,indent=2))
            return
        if args.out is None:
            raise ValueError("--out is needed to compile.")
        # Use the same source staging, flags, keyed object cache, and link order as the other replay builds.
        overlay = work/"package"
        overlay.mkdir()
        for name in ("source_revision.json","measured-base.patch","allocation.patch"):
            shutil.copyfile(REPLAY/name,overlay/name)
        (overlay/"replay.patch").write_bytes(delta)
        (overlay/"replay.cu").write_bytes(normalized(WAVE/"wave.cu"))
        spec = importlib.util.spec_from_file_location("water_source_builder",REPLAY/"build.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.PACKAGE = overlay
        args.packed_bits = None
        builder.build(args)
        manifest = args.out/"build.json"
        report = json.loads(manifest.read_text())
        report.pop("cache_bits",None)
        report.update(model="water_wave15_deployed_fit",nb=8,eqgate=True,radial_sidecar=None,
                      density_precision_bits=16,density_channels=16,logical_angular_bytes_per_atom=256,
                      allocated_angular_bytes_per_atom=512,staged_header_sha256=hashes)
        report["sha256"].update({"wave.cu":WRAPPER_HASH,"nb8.patch":sha(normalized(WAVE/"nb8.patch")),
                                 WEIGHT.name:sha(WEIGHT.read_bytes())})
        manifest.write_text(json.dumps(report,indent=2)+"\n")
        print(manifest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="New build directory.")
    parser.add_argument("--cache",type=Path,help="Optional content-keyed CUDA object directory.")
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--nvcc",default=os.environ.get("NVCC","/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--arch",default="sm_120")
    parser.add_argument("--check-sources",action="store_true",help="Reconstruct and hash the measured headers without compiling.")
    args=parser.parse_args()
    if args.jobs<1:
        parser.error("--jobs must be positive")
    main(args)
