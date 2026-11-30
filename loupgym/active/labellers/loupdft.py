"""The LoupDFT back end: a worker process in LoupDFT's own environment, exchanging files with the loop.

``LoupDFTLabeller(protocol, workdir).label(frames)`` writes ``workdir/job_NNNN/job.json``, runs
``loupdft_worker.py`` on it (by default ``~/environments/loupdft/bin/python`` with the LoupDFT checkout on its
path; ``command_prefix`` puts it behind ``ssh host`` or a GPU reservation such as
``local_gpu.py run --purpose ... --``), and reads ``results.jsonl`` back into records. The same job folder can be
copied to a workstation or a Colab VM and run there by hand (``run_job=False`` writes it and stops;
``read_job`` reads the results later).

Frames go to the worker grouped by trajectory and in time order, so the calculator's warm restarts apply.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms

from ..frames import frame_id
from ..protocol import Acceptance, Protocol
from . import Labeller

WORKER = Path(__file__).with_name("loupdft_worker.py")
DEFAULT_PYTHON = "~/environments/loupdft/bin/python"


def ordered_for_restarts(frames: Sequence[Atoms]) -> list[int]:
    """Indices of ``frames`` grouped by ``trajectory_id`` (first appearance) and sorted by ``time`` within."""
    groups: "OrderedDict[str, list[int]]" = OrderedDict()
    for i, a in enumerate(frames):
        groups.setdefault(str(a.info.get("trajectory_id", f"_single{i}")), []).append(i)
    order = []
    for idx in groups.values():
        order.extend(sorted(idx, key=lambda i: (int(frames[i].info.get("time", 0)), i)))
    return order


class LoupDFTLabeller(Labeller):
    def __init__(self, protocol: Protocol, workdir: str | Path, *, python: str = DEFAULT_PYTHON,
                 loupdft_root: str | None = None, command_prefix: Sequence[str] = (), env: dict | None = None,
                 acceptance: Acceptance | None = None, timeout_s: float | None = None, run_job: bool = True):
        if protocol.code != "loupdft":
            raise ValueError(f"LoupDFTLabeller needs a loupdft protocol, got {protocol.code!r}")
        if not protocol.pseudopotentials or protocol.ecut_ev is None:
            raise ValueError("a LoupDFT protocol needs pseudopotentials and ecut_ev")
        if not protocol.pseudo_sha256:
            protocol = protocol.with_pseudo_hashes()
        super().__init__(protocol, acceptance)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.python = os.path.expanduser(python)
        self.loupdft_root = loupdft_root or os.environ.get("LOUPDFT_ROOT")
        self.command_prefix = list(command_prefix)
        self.env = dict(env or {})
        self.timeout_s = timeout_s
        self.run_job = run_job
        self.jobs: list[Path] = []

    def _next_job_dir(self) -> Path:
        n = len(sorted(self.workdir.glob("job_*")))
        while (self.workdir / f"job_{n:04d}").exists():
            n += 1
        d = self.workdir / f"job_{n:04d}"
        d.mkdir()
        return d

    def write_job(self, frames: Sequence[Atoms], job_dir: Path | None = None) -> Path:
        job_dir = Path(job_dir) if job_dir is not None else self._next_job_dir()
        job_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in ordered_for_restarts(frames):
            a = frames[i]
            row = {"frame_id": frame_id(a), "numbers": [int(z) for z in a.numbers],
                   "positions": a.positions.tolist(), "cell": a.cell.array.tolist(),
                   "pbc": [bool(p) for p in a.pbc], "trajectory_id": a.info.get("trajectory_id"),
                   "time": int(a.info.get("time", 0)), "vacuum": bool(a.info.get("vacuum", False))}
            if np.any(a.get_initial_magnetic_moments()):
                row["magmoms"] = a.get_initial_magnetic_moments().tolist()
            rows.append(row)
        job = {"protocol": self.protocol.to_dict(), "protocol_hash": self.protocol_hash, "frames": rows}
        (job_dir / "job.json").write_text(json.dumps(job))
        self.jobs.append(job_dir)
        return job_dir

    def command(self, job_dir: Path) -> list[str]:
        cmd = [self.python, str(WORKER), str(job_dir)]
        if self.loupdft_root:
            cmd += ["--loupdft-root", str(self.loupdft_root)]
        return self.command_prefix + cmd

    def run(self, job_dir: Path) -> subprocess.CompletedProcess:
        env = {**os.environ, **self.env}
        log = open(job_dir / "worker.log", "a", encoding="utf-8")
        try:
            log.write("$ " + " ".join(shlex.quote(c) for c in self.command(job_dir)) + "\n")
            log.flush()
            return subprocess.run(self.command(job_dir), stdout=log, stderr=subprocess.STDOUT, env=env,
                                  timeout=self.timeout_s, check=False)
        finally:
            log.close()

    def read_job(self, frames: Sequence[Atoms], job_dir: Path, provenance=None, *, missing: str = "fail"):
        """Records of ``frames`` from the job's ``results.jsonl``. A frame without a result line is a ``failed``
        record (``missing="fail"``, after the worker has finished) or left out (``"skip"``: a job read while it
        runs or after its machine was lost, whose frames can be labelled later); ``self.missing`` counts them."""
        if missing not in ("fail", "skip"):
            raise ValueError(f"missing={missing!r}: expected 'fail' or 'skip'")
        lines = {}
        path = Path(job_dir) / "results.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue          # a line the worker was writing when it died
                lines[r["frame_id"]] = r
        worker = {}
        wpath = Path(job_dir) / "worker.json"
        if wpath.exists():
            worker = json.loads(wpath.read_text())
        raw, keep = [], []
        self.missing = 0
        for i, a in enumerate(frames):
            r = lines.get(frame_id(a))
            self.missing += r is None
            if r is None and missing == "skip":
                continue
            keep.append(i)
            if r is None:
                raw.append({"ok": False, "details": {"errors": ["no result from the worker"], "tries": 0}})
                continue
            details = dict(r.get("details", {}))
            details["wall_s"] = r.get("wall_s")
            out = {"ok": bool(r.get("ok")), "details": details,
                   "provenance": {"code_version": worker.get("code", {}), "job": str(job_dir)}}
            if out["ok"]:
                out.update({k: r.get(k) for k in ("energy", "forces", "stress", "energy_d3", "forces_d3",
                                                  "stress_d3")})
            if r.get("wall_s"):
                self.counts["seconds"] += float(r["wall_s"])
            raw.append(out)
        if provenance is not None and not isinstance(provenance, Mapping):
            provenance = [provenance[i] for i in keep]
        return self._finish([frames[i] for i in keep], raw, provenance)

    def label(self, frames, *, provenance=None):
        job_dir = self.write_job(frames)
        if not self.run_job:
            return []
        self.run(job_dir)
        return self.read_job(frames, job_dir, provenance)
