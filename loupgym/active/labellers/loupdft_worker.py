"""LoupDFT labelling worker: runs in LoupDFT's own environment (numpy, ASE, loupdft), imports nothing of LoupMD.

    python loupdft_worker.py JOB_DIR [--loupdft-root /path/to/LoupDFT]

Reads ``JOB_DIR/job.json`` (the protocol, the frames in the order to label them, what to compute), and appends one
line per frame to ``JOB_DIR/results.jsonl`` (flushed and synced), so a worker that dies keeps what it finished; a
restarted worker skips the frames already there. ``JOB_DIR/worker.json`` gets the code versions and a summary.

One frame per try through ``loupdft.calculator.LoupDFT`` (eV, A). The calculator is kept along a trajectory, so
frames of one trajectory (sent in time order) start from the previous frame's state; a new trajectory, a
different cell or a failure starts cold. A frame that fails is tried once more from a cold start with twice the
SCF iterations; a second failure gives a ``failed`` line. The physics is never changed on a retry (no added
smearing), since that would be another protocol.

``--engine KEY=VALUE`` (repeatable) passes a setting of the machine, not of the physics, to LoupDFT's engine: the
arena's size on a card it would not otherwise fit (``arena_mb=39000``). It is recorded in ``worker.json``, never
in the protocol, and may not name one of the protocol's own SCF settings.

Units of a result line: energy eV (the free energy, plus D3 when the protocol has it), forces eV/A, stress
3x3 eV/A^3 with ASE's sign; the D3 part apart (``energy_d3``, ``forces_d3``, ``stress_d3``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HARTREE = 27.211386245988
BOHR = 0.529177210903


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _code_version(root):
    out = {"python": sys.version.split()[0]}
    try:
        import loupdft
        out["loupdft_path"] = str(Path(loupdft.__file__).resolve().parent)
    except Exception:  # noqa: BLE001
        pass
    if root:
        try:
            out["loupdft_git"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                                text=True, timeout=20).stdout.strip() or None
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=20).stdout.strip()
            out["loupdft_dirty"] = bool(dirty)
        except Exception:  # noqa: BLE001
            out["loupdft_git"] = None
    try:
        from loupdft import _lib
        lib = getattr(_lib, "_path", None) or os.environ.get("LOUPDFT_LIB")
        if lib and Path(lib).is_file():
            out["lib"] = str(lib)
            out["lib_sha256"] = _sha256(lib)
    except Exception:  # noqa: BLE001
        pass
    return out


def _kpts(protocol, cell):
    if protocol.get("kpts"):
        return tuple(int(k) for k in protocol["kpts"])
    ks = protocol.get("kspacing")
    if not ks:
        return (1, 1, 1)
    rec = 2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=float)).T
    return tuple(max(1, int(np.ceil(np.linalg.norm(b) / ks - 1e-9))) for b in rec)


def pseudopotentials(protocol, pseudo_dir=None) -> dict:
    """{element: file} of the protocol, each checked against the protocol's SHA-256. ``pseudo_dir``: look the
    files up by name in that folder instead of at the protocol's paths (a job run on another machine)."""
    out = {}
    hashes = dict(protocol.get("pseudo_sha256", []))
    for el, path in protocol["pseudopotentials"]:
        p = Path(pseudo_dir) / Path(path).name if pseudo_dir else Path(path)
        if not p.is_file():
            raise SystemExit(f"pseudopotential of {el}: no file {p}")
        expected = hashes.get(el)
        if expected and _sha256(p) != expected:
            raise SystemExit(f"pseudopotential {p}: SHA-256 differs from the protocol's")
        out[el] = str(p)
    return out


def engine_options(items) -> dict:
    """{key: number} of ``--engine KEY=VALUE`` arguments."""
    out = {}
    for it in items or ():
        key, sep, value = str(it).partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--engine {it!r}: expected KEY=VALUE")
        out[key.strip()] = float(value) if any(c in value for c in ".eE") else int(value)
    return out


def _calculator(protocol, cell, attempt, pseudos=None, engine=None):
    from loupdft.calculator import LoupDFT

    scf = {str(k): v for k, v in protocol.get("scf", [])}
    clash = sorted(set(engine or {}) & set(scf))
    if clash:
        raise SystemExit(f"--engine may not change the protocol's own settings: {clash}")
    scf.update(engine or {})
    if attempt > 0:
        scf["scf_max_iter"] = int(2 * scf.get("scf_max_iter", 100))
    kw = dict(pseudopotentials=pseudos or dict(protocol["pseudopotentials"]), ecut=float(protocol["ecut_ev"]),
              kpts=_kpts(protocol, cell), xc=protocol["xc"].lower(), d3=False, reuse=True, scf=scf or None)
    if protocol.get("kshift"):
        kw["kshift"] = tuple(int(s) for s in protocol["kshift"])
    if protocol.get("smearing"):
        kw["smearing"] = (protocol["smearing"][0], float(protocol["smearing"][1]))
    if protocol.get("spin"):
        kw["spinpol"] = True
    return LoupDFT(**kw)


def _d3(atoms, xc):
    from loupdft.dispersion import d3

    r = d3(np.asarray(atoms.cell) / BOHR, atoms.get_atomic_numbers(), atoms.get_scaled_positions(wrap=False), xc,
           gradients=True)
    sig = -np.asarray(r["stress"]) * HARTREE / BOHR ** 3
    return r["energy"] * HARTREE, np.asarray(r["forces"]) * HARTREE / BOHR, sig


def _details(last):
    keep = ("converged", "iterations", "rho_err", "eig_residual", "top_occupation", "gap", "magnetization",
            "restarted", "nk", "nsym", "scf_de", "xl_accepted")
    out = {}
    for k in keep:
        if k in last:
            v = last[k]
            out[k] = bool(v) if isinstance(v, (bool, np.bool_)) else (int(v) if isinstance(v, (int, np.integer))
                                                                      else float(v))
    if "gap" in out:
        out["gap_ev"] = out.pop("gap") * HARTREE
    return out


def _voigt_to_full(s):
    xx, yy, zz, yz, xz, xy = (float(x) for x in s)
    return [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]


def label_frame(atoms, protocol, want_stress, calc):
    """(result dict, calculator) for one try; raises on failure."""
    t0 = time.perf_counter()
    atoms.calc = calc
    props = ["energy", "forces"] + (["stress"] if want_stress else [])
    calc.calculate(atoms, props)
    e = float(calc.results["energy"])
    f = np.asarray(calc.results["forces"], dtype=float)
    s = _voigt_to_full(calc.results["stress"]) if want_stress else None
    out = {"details": _details(calc.last or {}), "wall_s": round(time.perf_counter() - t0, 4)}
    if protocol.get("d3"):
        ed, fd, sd = _d3(atoms, protocol["xc"].lower())
        e += ed
        f = f + fd
        out["energy_d3"], out["forces_d3"] = ed, fd.tolist()
        if want_stress:
            sd_full = np.asarray(_voigt_to_full([sd[0, 0], sd[1, 1], sd[2, 2], sd[1, 2], sd[0, 2], sd[0, 1]]))
            s = (np.asarray(s) + sd_full).tolist()
            out["stress_d3"] = sd_full.tolist()
    out.update(energy=e, forces=f.tolist(), stress=s)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("job_dir", type=Path)
    p.add_argument("--loupdft-root", default=os.environ.get("LOUPDFT_ROOT"), help="LoupDFT checkout (on sys.path)")
    p.add_argument("--pseudo-dir", default=None,
                   help="folder holding the protocol's pseudopotential files by name (a job run elsewhere)")
    p.add_argument("--engine", action="append", default=[], metavar="KEY=VALUE",
                   help="an engine setting of this machine, not of the physics (arena_mb=39000); repeatable")
    args = p.parse_args(argv)
    engine = engine_options(args.engine)
    if args.loupdft_root:
        sys.path.insert(0, str(args.loupdft_root))
    from ase import Atoms

    job = json.loads((args.job_dir / "job.json").read_text())
    protocol = job["protocol"]
    want_stress_default = bool(protocol.get("stress", True))
    pseudos = pseudopotentials(protocol, args.pseudo_dir)
    results = args.job_dir / "results.jsonl"
    done = set()
    if results.exists():
        for line in results.read_text().splitlines():
            try:
                done.add(json.loads(line)["frame_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    info = {"code": _code_version(args.loupdft_root), "started": time.time(), "frames": len(job["frames"]),
            "skipped_done": len(done), "engine": engine}
    (args.job_dir / "worker.json").write_text(json.dumps(info, indent=1))

    calc, calc_key = None, None
    n_ok = n_failed = 0
    with open(results, "a", encoding="utf-8") as out:
        for fr in job["frames"]:
            if fr["frame_id"] in done:
                continue
            atoms = Atoms(numbers=fr["numbers"], positions=fr["positions"], cell=fr["cell"], pbc=fr["pbc"])
            if fr.get("magmoms") is not None:
                atoms.set_initial_magnetic_moments(fr["magmoms"])
            want_stress = want_stress_default and all(fr["pbc"]) and not fr.get("vacuum", False)
            key = (fr.get("trajectory_id"), tuple(np.round(np.asarray(fr["cell"], float), 8).ravel()))
            errors = []
            line = None
            t0 = time.perf_counter()
            for attempt in range(2):
                if attempt > 0 or calc is None or key != calc_key:
                    if calc is not None:
                        calc.close()
                    calc, calc_key = _calculator(protocol, atoms.cell.array, attempt, pseudos, engine), key
                try:
                    r = label_frame(atoms, protocol, want_stress, calc)
                except Exception as err:  # noqa: BLE001 - one failed try; the next starts cold
                    errors.append(f"{type(err).__name__}: {err}")
                    if os.environ.get("LOUP_WORKER_TRACEBACK"):
                        traceback.print_exc()
                    calc.close()
                    calc, calc_key = None, None
                    continue
                r["details"].update(tries=attempt + 1, errors=errors, kpts=list(_kpts(protocol, atoms.cell.array)),
                                    kshift=list(protocol.get("kshift") or (0, 0, 0)))
                line = {"frame_id": fr["frame_id"], "ok": True, **r}
                break
            if line is None:
                line = {"frame_id": fr["frame_id"], "ok": False,
                        "details": {"tries": 2, "errors": errors}, "wall_s": round(time.perf_counter() - t0, 4)}
                n_failed += 1
            else:
                n_ok += 1
            out.write(json.dumps(line) + "\n")
            out.flush()
            os.fsync(out.fileno())
    if calc is not None:
        calc.close()
    info.update(finished=time.time(), ok=n_ok, failed=n_failed)
    (args.job_dir / "worker.json").write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
