"""Stress prediction of the CUDA fine-tune library (``mace_ft_eval_batch_s``): against central finite differences of
the energy under a strain, and against the engine's stress."""
from __future__ import annotations

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import CudaMaceTrainer, build_frame_graph, collate_graphs
from loupmd import LoupEngine

from gpu_support import srtio3

Z2SP = {8: 0, 22: 1, 38: 2}  # the bundle of the ``sto_bundle`` fixture: elements sorted by atomic number


def _frame(shape: str):
    """Rattled 2x2x2 SrTiO3, cubic or with a sheared, stretched cell."""
    at = srtio3(2)
    if shape == "triclinic":
        m = np.array([[1.00, 0.03, 0.02], [0.01, 1.02, 0.04], [0.00, 0.02, 0.98]])
        at.set_cell(at.cell.array @ m, scale_atoms=True)
    at.rattle(stdev=0.05, seed=7)
    return at


def _energy(tr: CudaMaceTrainer, at) -> float:
    b = collate_graphs([build_frame_graph(at, Z2SP, tr.r_max)])
    return float(tr.eval_batch(b)[0][0])


def _fd_strain_stress(tr: CudaMaceTrainer, at, h: float) -> np.ndarray:
    """sigma = (1 / V) dE/d(eps) by central differences, eps symmetric on the cell and the positions (eV/A^3)."""
    vol = abs(np.linalg.det(at.cell.array))
    out = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            e_pm = []
            for sign in (1.0, -1.0):
                eps = np.zeros((3, 3))
                eps[a, b] = eps[b, a] = sign * h
                strained = at.copy()
                strained.set_cell(at.cell.array @ (np.eye(3) + eps), scale_atoms=True)
                e_pm.append(_energy(tr, strained))
            # a symmetric off-diagonal eps moves E by V (sigma_ab + sigma_ba) h = 2 V sigma_ab h
            out[a, b] = out[b, a] = (e_pm[0] - e_pm[1]) / (2.0 * h * vol) / (1.0 if a == b else 2.0)
    return out


@pytest.mark.parametrize("shape", ["cubic", "triclinic"])
def test_stress_matches_fd_and_engine(sto_bundle, shape):
    at = _frame(shape)
    tr = CudaMaceTrainer(sto_bundle, strategy="full")
    b = collate_graphs([build_frame_graph(at, Z2SP, tr.r_max)])
    E, F, S = tr.eval_batch_s(b, stress=True)
    S = S.reshape(3, 3)
    S_fd = _fd_strain_stress(tr, at, h=1e-3)
    np.testing.assert_allclose(S, S_fd, rtol=1e-2, atol=1e-5)
    eng = LoupEngine(sto_bundle, device_id=0)
    eng.set_system(at.numbers, at.get_masses(), skin=0.5)
    _, _, S_eng = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
    assert np.max(np.abs(S - np.asarray(S_eng).reshape(3, 3))) < 1e-5
    assert np.allclose(S, S.T)
