"""SWA running average and whole-tensor access of the CUDA fine-tune library."""
from __future__ import annotations

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import (
    W_EMA,
    W_LIVE,
    W_SWA,
    CudaMaceTrainer,
    build_frame_graph,
    collate_graphs,
)

from gpu_support import srtio3

Z2SP = {8: 0, 22: 1, 38: 2}  # the bundle of the ``sto_bundle`` fixture: elements sorted by atomic number


def _perturb(tr: CudaMaceTrainer, idx, rng, scale: float = 1e-3) -> None:
    for i in idx:
        v = tr.get_param(i, 0)
        tr.set_param(i, 0, v + rng.normal(0, scale, v.shape).astype(np.float32))


def test_swa_is_mean_of_snapshots_and_saves(sto_bundle, tmp_path):
    tr = CudaMaceTrainer(sto_bundle, strategy="full")
    idx = [i for i, _, _, t in tr.list_params() if t][:3]
    rng = np.random.default_rng(0)
    snaps = []
    for k in range(4):
        for i in idx:
            v = tr.get_param(i, 0) + rng.normal(0, 1e-3, tr.get_param(i, 0).shape).astype(np.float32)
            tr.set_param(i, 0, v)
        snaps.append([tr.get_param(i, 0) for i in idx])
        tr.swa_update()
    assert tr._lib.mace_ft_swa_count(tr._h) == 4
    for j, i in enumerate(idx):
        np.testing.assert_allclose(tr.get_param(i, 3), np.mean([s[j] for s in snaps], axis=0), rtol=0, atol=1e-6)
    tr.save(tmp_path / "swa.loup", weights=W_SWA)
    tr2 = CudaMaceTrainer(tmp_path / "swa.loup", strategy="full")
    np.testing.assert_array_equal(tr2.get_param(idx[0], 0), tr.get_param(idx[0], 3))
    # the live weights are back in place after the save
    np.testing.assert_array_equal(tr.get_param(idx[0], 0), snaps[-1][0])


def test_swa_save_before_update_raises(sto_bundle, tmp_path):
    with pytest.raises(RuntimeError, match="no SWA average yet"):
        CudaMaceTrainer(sto_bundle).save(tmp_path / "x.loup", weights=W_SWA)


def test_swa_eval_swaps_weights_and_restores(sto_bundle):
    tr = CudaMaceTrainer(sto_bundle, strategy="full")
    at = srtio3(2)
    at.rattle(stdev=0.05, seed=3)
    batch = collate_graphs([build_frame_graph(at, Z2SP, tr.r_max)])
    with pytest.raises(RuntimeError, match="no SWA average yet"):
        tr.eval_batch_s(batch, weights=W_SWA)
    idx = [i for i, _, _, t in tr.list_params() if t]
    e_base = tr.eval_batch_s(batch, weights=W_LIVE)[0]
    tr.swa_update()  # SWA = the base weights
    _perturb(tr, idx[:20], np.random.default_rng(1), scale=2e-2)
    live0 = tr.get_param(idx[0], 0)
    e_live = tr.eval_batch_s(batch, weights=W_LIVE)[0]
    assert abs(e_live[0] - e_base[0]) > 1e-6  # the perturbation changed the live energy
    np.testing.assert_allclose(tr.eval_batch_s(batch, weights=W_SWA)[0], e_base, rtol=0, atol=1e-5)
    np.testing.assert_allclose(tr.eval_batch_s(batch, weights=W_EMA)[0], e_base, rtol=0, atol=1e-5)
    # the swap is undone: the live weights and the live energy are back (energies vary at the 1e-6 level, atomics)
    np.testing.assert_array_equal(tr.get_param(idx[0], 0), live0)
    np.testing.assert_allclose(tr.eval_batch_s(batch, weights=W_LIVE)[0], e_live, rtol=0, atol=1e-5)


def test_param_access_buffers(sto_bundle):
    tr = CudaMaceTrainer(sto_bundle, strategy="readout")
    params = tr.list_params()
    frozen = next(i for i, _, _, t in params if not t)
    train = next(i for i, _, _, t in params if t)
    # EMA and anchor start as copies of the base value; the gradient starts at zero
    v = tr.get_param(train, 0)
    np.testing.assert_array_equal(tr.get_param(train, 2), v)
    np.testing.assert_array_equal(tr.get_param(train, 4), v)
    assert not tr.get_param(train, 1).any()
    g = np.arange(v.size, dtype=np.float32)
    tr.set_param(train, 1, g)
    np.testing.assert_array_equal(tr.get_param(train, 1), g)
    with pytest.raises(RuntimeError):
        tr.get_param(train, 3)  # no SWA average yet
    tr.swa_update()
    np.testing.assert_array_equal(tr.get_param(train, 3), v)
    with pytest.raises(RuntimeError):
        tr.get_param(frozen, 3)  # frozen tensors have no SWA buffer
    with pytest.raises(RuntimeError):
        tr.set_param(train, 3, v)  # only value and gradient can be set
    with pytest.raises(ValueError):
        tr.set_param(train, 0, v[:-1])
