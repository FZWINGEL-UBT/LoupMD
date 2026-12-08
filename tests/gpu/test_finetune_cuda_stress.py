"""Stress of the CUDA fine-tune library: the prediction (``mace_ft_eval_batch_s``) against central finite differences
of the energy under a strain and against the engine's stress; the stress loss and its gradient
(``mace_ft_backward_batch_s``) against central finite differences of the loss in the weights."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import (
    CudaMaceTrainer,
    _ptr_d,
    _ptr_f,
    _ptr_i,
    build_frame_graph,
    collate_graphs,
)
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


# ----------------------------------------------------------------------------------------------- stress loss
def _trainer_and_batch(bundle, s_ref_offset: float = 0.0):
    """A trainer and a batch of two frames (cubic and triclinic, 40 atoms each), so the per-graph mapping of the
    stress kernels is exercised. The references are the model's own values plus a perturbation: S_ref = model stress
    + ``s_ref_offset`` * sym(random), E_ref and F_ref likewise, so that every loss term and its gradient are non-zero."""
    tr = CudaMaceTrainer(bundle, strategy="full")
    b = collate_graphs([build_frame_graph(_frame(shape), Z2SP, tr.r_max) for shape in ("cubic", "triclinic")])
    E, F, S = tr.eval_batch_s(b, stress=True)
    rng = np.random.default_rng(3)
    b["E_ref"] = np.ascontiguousarray(E + 0.02 * b["graph_natoms"])
    b["F_ref"] = np.ascontiguousarray((F + 0.05 * rng.standard_normal(F.shape)).astype(np.float32).reshape(-1))
    r = rng.standard_normal((b["G"], 3, 3))
    b["S_ref"] = np.ascontiguousarray(S.reshape(-1, 3, 3) + s_ref_offset * 0.5 * (r + r.transpose(0, 2, 1))).reshape(-1)
    b["has_stress"] = True
    return tr, b


def _tensors(tr: CudaMaceTrainer, prefixes) -> list[int]:
    """Index of the first trainable tensor of each layer whose name contains each prefix."""
    out = []
    for prefix in prefixes:
        seen = set()
        for idx, name, numel, trainable in tr.list_params():
            layer = name.split(".")[0]
            if trainable and numel > 0 and prefix in name and layer not in seen:
                seen.add(layer)
                out.append(idx)
    return out


def _numel(tr: CudaMaceTrainer, idx: int) -> int:
    return tr.list_params()[idx][2]


def _loss(tr: CudaMaceTrainer, b: dict, weights) -> float:
    we, wf, ws = weights
    tr.zero_grad()
    return tr.backward_batch(b, we, wf, w_s=ws)


def _fd_loss(tr: CudaMaceTrainer, b: dict, idx: int, elem: int, weights, h: float) -> float:
    """dLoss/dw of one weight element by a central difference, through ``set_param_elem``."""
    w0 = tr.get_param_elem(idx, elem)[0]
    w_hi, w_lo = np.float32(w0 + h), np.float32(w0 - h)
    tr.set_param_elem(idx, elem, float(w_hi))
    l_hi = _loss(tr, b, weights)
    tr.set_param_elem(idx, elem, float(w_lo))
    l_lo = _loss(tr, b, weights)
    tr.set_param_elem(idx, elem, w0)
    return (l_hi - l_lo) / float(w_hi - w_lo)


def _steepest_elems(tr: CudaMaceTrainer, idx: int, k: int, seed: int, pool: int = 300) -> list[int]:
    """``k`` elements of a tensor with the largest gradient out of ``pool`` random ones (the gradient at the current
    weights), so that the comparison is not made on elements whose gradient is below the noise."""
    rng = np.random.default_rng(seed)
    numel = _numel(tr, idx)
    cand = rng.choice(numel, size=min(pool, numel), replace=False)
    mag = np.array([abs(tr.get_param_elem(idx, int(e))[1]) for e in cand])
    return [int(e) for e in cand[np.argsort(-mag)[:k]]]


@pytest.mark.parametrize("weights", [(0.0, 0.0, 1.0), (1.0, 100.0, 10.0)])
def test_stress_loss_gradient_matches_fd(sto_bundle, weights):
    tr, b = _trainer_and_batch(sto_bundle, s_ref_offset=0.01)
    idxs = _tensors(tr, ["first_C0", "W_up", "W_lin", "prod_w", "W_p", "W_sc", "ro_"])
    _loss(tr, b, weights)
    picked = {idx: _steepest_elems(tr, idx, k=5, seed=idx) for idx in idxs}
    # Layer 0's W_up and W_lin (like the embedding, not listed) do not reach the loss of this model: its first layer
    # works from the species through first_C0. Their gradient is zero and so is the true one.
    dead = {tr.list_params()[i][1] for i, elems in picked.items() if all(tr.get_param_elem(i, e)[1] == 0.0 for e in elems)}
    assert dead <= {"L0.W_up_0", "L0.W_lin_0"}, dead
    samples = [(idx, elem) for idx, elems in picked.items() if tr.list_params()[idx][1] not in dead for elem in elems]
    assert len(samples) >= 9 * 5
    g_max = max(abs(tr.get_param_elem(idx, elem)[1]) for idx, elem in samples)
    assert g_max > 0.0
    for idx, elem in samples:
        _loss(tr, b, weights)
        g = tr.get_param_elem(idx, elem)[1]
        # h = 3e-3: at 1e-3 the float32 noise of the force term (weight 100) alone is up to 5 % of a gradient, at 1e-2
        # the curvature is (6 % on first_C0); at 3e-3 the worst measured error is 1.4 % (all terms), 0.1 % (stress only)
        g_fd = _fd_loss(tr, b, idx, elem, weights, h=3e-3)
        assert g == pytest.approx(g_fd, rel=5e-2, abs=1e-3 * g_max), (tr.list_params()[idx][1], elem)


def test_stress_loss_value_and_weight_gating(sto_bundle):
    tr, b = _trainer_and_batch(sto_bundle, s_ref_offset=0.01)
    _, _, S = tr.eval_batch_s(b, stress=True)
    expect = 4.0 / (9 * b["G"]) * float(np.sum((S - b["S_ref"]) ** 2 * np.repeat(b["graph_w"], 9)))
    assert _loss(tr, b, (0.0, 0.0, 4.0)) == pytest.approx(expect, rel=1e-4)
    base = _loss(tr, b, (1.0, 10.0, 0.0))
    # w_s without ``has_stress`` leaves the loss alone; with it the stress term is added
    b["has_stress"] = False
    assert _loss(tr, b, (1.0, 10.0, 4.0)) == pytest.approx(base, rel=1e-5)
    b["has_stress"] = True
    assert _loss(tr, b, (1.0, 10.0, 4.0)) == pytest.approx(base + expect, rel=1e-4)


def _call_old_backward(tr: CudaMaceTrainer, b: dict, w_e: float, w_f: float) -> float:
    """``mace_ft_backward_batch`` (the entry point before the stress term) through raw ctypes."""
    loss = ctypes.c_double()
    rc = tr._lib.mace_ft_backward_batch(
        tr._h, b["G"], b["N"], b["E"],
        _ptr_i(b["species"]), _ptr_i(b["atom_graph"]), _ptr_i(b["graph_natoms"]), _ptr_f(b["graph_w"]),
        _ptr_i(b["senders"]), _ptr_i(b["receivers"]), _ptr_f(b["vec_len"]), _ptr_d(b["pos64"]), _ptr_d(b["cells"]),
        _ptr_d(b["E_ref"]), _ptr_f(b["F_ref"]), float(w_e), float(w_f), 1.0, ctypes.byref(loss),
    )
    assert rc == 0, tr._err()
    return float(loss.value)


def _grad_sample(tr: CudaMaceTrainer) -> np.ndarray:
    """The gradient at 60 fixed random elements of every trainable tensor."""
    rng = np.random.default_rng(11)
    out = []
    for idx, _, numel, trainable in tr.list_params():
        if trainable and numel > 0:
            out += [tr.get_param_elem(idx, int(e))[1] for e in rng.choice(numel, size=min(60, numel), replace=False)]
    return np.array(out)


def test_force_only_path_unchanged_by_stress_entry(sto_bundle):
    tr, b = _trainer_and_batch(sto_bundle)
    tr.zero_grad()
    l_old = _call_old_backward(tr, b, 1.0, 100.0)
    g_old = _grad_sample(tr)
    tr.zero_grad()
    l_new = tr.backward_batch(b, 1.0, 100.0, w_s=0.0)
    g_new = _grad_sample(tr)
    # the same code runs under both entry points; the bound is the run-to-run spread of float atomics
    # (measured: loss 1.5e-6 relative, gradients 4e-5 of the largest one), with a margin
    assert l_old == pytest.approx(l_new, rel=2e-5)
    np.testing.assert_allclose(g_old, g_new, rtol=1e-3, atol=3e-4 * np.max(np.abs(g_old)))
