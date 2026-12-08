"""Build the private rank-four WS water engine and its stock-forward control from source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[3]


def build(args):
    flags = ["-O3", "-std=c++17", f"-arch={args.arch}", "-DLOUPT_WS_USE_E4=1"]
    version = subprocess.check_output([args.nvcc, "--version"])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="loupt-rank4-") as temp:
        temp = Path(temp)
        stock = temp / "stock/src/train/loupt"
        stock.mkdir(parents=True)
        for path in (REPO / "src/train/loupt").iterdir():
            if path.suffix in {".cu", ".cuh", ".hpp"}:
                shutil.copyfile(path, stock / path.name)
        lrsk = stock.parent / "lrsk"
        lrsk.mkdir()
        shutil.copyfile(REPO / "src/train/lrsk/lrsk_full_soap.cuh", lrsk / "lrsk_full_soap.cuh")
        # Source checkouts on Windows may contain CRLF. Normalize only the temporary snapshot.
        for path in (temp / "stock").rglob("*"):
            if path.is_file():
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        patched = temp / "rank4/src/train/loupt"
        shutil.copytree(temp / "stock", temp / "rank4")
        subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", str(PACKAGE / "radial-engine.patch")],
                       cwd=temp / "rank4", check=True)

        def source_key(source):
            key = hashlib.sha256(version)
            for path in sorted(source.parent.rglob("*")):
                if path.is_file():
                    key.update(str(path.relative_to(source.parent)).encode() + b"\0" + path.read_bytes())
            return key.digest()

        keys = {source: source_key(source) for source in (stock, patched)}
        main_args = ["-DLOUPT_NO_TC", "-DLOUPT_ENABLE_WS", "-DLOUPT_WS_SPLIT"]
        units = [("main", patched, "loupt.cu", main_args)]
        for p in range(7):
            part = ["-DLOUPT_WS_SPLIT", f"-DLOUPT_WS_PART={p}"]
            units.append((f"p{p}", stock, "loupt_ws_part.cu", part))
            if p == 2:
                units.append(("p2_rank4", patched, "loupt_ws_part.cu", part))

        def compile_one(unit):
            name, source, filename, defines = unit
            target = temp / f"{name}.o"
            options = [*flags, *defines, "--split-compile=2"]
            digest = hashlib.sha256(keys[source] + "\0".join([filename, *options]).encode()).hexdigest()
            cached = args.cache / f"{digest}.o" if args.cache else None
            if cached and cached.is_file():
                shutil.copyfile(cached, target)
                return
            print(f"Compiling {name}", flush=True)
            subprocess.run([args.nvcc, *options, "-c", source / filename, "-o", target], check=True)
            if cached:
                with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as staged:
                    with target.open("rb") as obj:
                        shutil.copyfileobj(obj, staged)
                os.replace(staged.name, cached)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(compile_one, units))
        for binary, part2 in [("rank4_ws", "p2_rank4"), ("stock_probe", "p2")]:
            objects = [temp / f"{k}.o" for k in ["main", "p0", "p1", part2, "p3", "p4", "p5", "p6"]]
            subprocess.run([args.nvcc, f"-arch={args.arch}", *objects, "-lcublas", "-o", args.out / binary],
                           check=True)
            print(args.out / binary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cache", type=Path, help="Optional content-addressed CUDA object cache.")
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--arch", default="sm_120")
    cli.add_argument("--nvcc", default=os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"))
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    build(args)
