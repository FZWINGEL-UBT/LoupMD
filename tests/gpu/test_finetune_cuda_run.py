"""End-to-end runs of the CUDA fine-tune backend (``loupgym.finetune(..., backend="cuda")``)."""
from __future__ import annotations

import numpy as np
import pytest
from ase.io import write
from ase.stress import full_3x3_to_voigt_6_stress

import loupgym
from loupmd import LoupEngine

from gpu_support import srtio3


def _write_frames(path, bundle, n: int, seed: int = 0):
    """``n`` rattled, slightly strained 2x2x2 SrTiO3 frames labelled with the base model (``bundle``) plus noise:
    energy, forces and stress (Voigt), written to ``path / "train.xyz"``."""
    rng = np.random.default_rng(seed)
    eng = LoupEngine(bundle, device_id=0)
    frames = []
    for k in range(n):
        at = srtio3(2)
        strain = np.eye(3) + rng.normal(0.0, 0.01, (3, 3))
        at.set_cell(at.cell.array @ (0.5 * (strain + strain.T)), scale_atoms=True)
        at.rattle(stdev=0.05, seed=seed + k)
        eng.set_system(at.numbers, at.get_masses(), skin=0.5)
        e, f, s = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
        at.info["REF_energy"] = float(e) + rng.normal(0.0, 0.02)
        at.arrays["REF_forces"] = np.asarray(f, dtype=np.float64) + rng.normal(0.0, 0.02, (len(at), 3))
        noise = rng.normal(0.0, 2e-4, (3, 3))
        at.info["REF_stress"] = full_3x3_to_voigt_6_stress(np.asarray(s).reshape(3, 3) + 0.5 * (noise + noise.T))
        frames.append(at)
    out = path / "train.xyz"
    write(out, frames, format="extxyz")
    return out


def test_cuda_finetune_soap_swa_stress_smoke(model_path, sto_bundle, tmp_path):
    r = loupgym.finetune(model=model_path, trusted=True, train_data=_write_frames(tmp_path, sto_bundle, 12),
                         backend="cuda", optimizer="soap", swa_epochs=2, epochs=2, lr=1e-4, output=tmp_path / "out")
    rep = r.report
    print({k: rep[k] for k in ("optimizer", "final_weights", "stress_weight", "swa_lr", "test_metrics",
                               "gate_metrics", "soap_stats", "history")})
    assert rep["final_weights"] == "swa_average" and rep["stress_weight"] == 10.0
    assert rep["test_metrics"]["s_gpa"] is not None and rep["gate_passed"]
    assert rep["gate_metrics"]["dS_max_ev_a3"] is not None
    assert [h["stage"] for h in rep["history"]][-1] == "swa" and rep["soap_stats"]["refreshes"] >= 1
    assert rep["swa_epochs"] == 2 and rep["swa_lr"] == pytest.approx(1e-5) and rep["optimizer"]["kind"] == "soap"
