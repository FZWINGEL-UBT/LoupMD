"""Optimizer options of the CUDA fine-tune library: the explicit AdamW defaults against the implicit ones."""
from __future__ import annotations

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import CudaMaceTrainer, build_frame_graph, collate_graphs
from loupgym.finetune.optim import cuda_optimizer_config

from gpu_support import srtio3

Z2SP = {8: 0, 22: 1, 38: 2}  # the bundle of the ``sto_bundle`` fixture: elements sorted by atomic number


def _batch(tr: CudaMaceTrainer, seed: int) -> dict:
    """Two rattled 2x2x2 SrTiO3 frames whose references are the model's own values plus a perturbation."""
    frames = []
    for k in (1, 2):
        at = srtio3(2)
        at.rattle(stdev=0.05, seed=10 * seed + k)
        frames.append(build_frame_graph(at, Z2SP, tr.r_max))
    b = collate_graphs(frames)
    E, F, _ = tr.eval_batch_s(b)
    rng = np.random.default_rng(3 + seed)
    b["E_ref"] = np.ascontiguousarray(E + 0.02 * b["graph_natoms"])
    b["F_ref"] = np.ascontiguousarray((F + 0.05 * rng.standard_normal(F.shape)).astype(np.float32).reshape(-1))
    return b


def _steps(trainers: list[CudaMaceTrainer], n: int, seed: int, lr: float = 1e-4) -> None:
    """``n`` optimizer steps (lr 1e-4) of every trainer on the gradients of the first one's backward pass on a batch.

    The gradient accumulation uses float atomics, so two trainers' own backward passes differ at the 1e-5 level
    (measured: the 3-step weights of two identical AdamW trainers differ by up to 3e-5, since Adam turns the sign of a
    tiny gradient into a step of lr). Handing the same gradient tensors to all trainers leaves the optimizer step as
    the only thing that can make them differ."""
    lead = trainers[0]
    b = _batch(lead, seed)
    train = _trainable(lead)
    for tr in trainers[1:]:
        tr.eval_batch_s(b)  # allocates the workspace a step needs; only the first trainer runs a backward pass
    for _ in range(n):
        lead.zero_grad()
        lead.backward_batch(b, 1.0, 100.0)
        for tr in trainers[1:]:
            for i in train:
                tr.set_param(i, 1, lead.get_param(i, 1))
        for tr in trainers:
            tr.step(lr, lr)


def _trainable(tr: CudaMaceTrainer) -> list[int]:
    return [i for i, _, n, t in tr.list_params() if t and n > 0]


def _max_diffs(a: CudaMaceTrainer, b: CudaMaceTrainer) -> list[float]:
    return [float(np.max(np.abs(a.get_param(i, 0) - b.get_param(i, 0)))) for i in _trainable(a)]


def test_adamw_explicit_defaults_equal_implicit(sto_bundle):
    a, b = (CudaMaceTrainer(sto_bundle, strategy="full") for _ in range(2))
    b.set_optimizer(cuda_optimizer_config({"kind": "adamw", "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 1e-6}))
    _steps([a, b], n=3, seed=0)
    for i in _trainable(a):
        np.testing.assert_allclose(a.get_param(i, 0), b.get_param(i, 0), rtol=0, atol=0)  # same kernel, same arguments


def test_options_reach_the_step(sto_bundle):
    """Other betas move the weights; the implicit and explicit defaults do not."""
    a, b, c = (CudaMaceTrainer(sto_bundle, strategy="full") for _ in range(3))
    b.set_optimizer(cuda_optimizer_config({"kind": "adamw", "betas": (0.5, 0.9)}))
    _steps([a, b, c], n=3, seed=0)
    assert max(_max_diffs(a, c)) == 0.0
    assert max(_max_diffs(a, b)) > 1e-6


def test_set_optimizer_refuses_bad_values_and_late_calls(sto_bundle):
    tr = CudaMaceTrainer(sto_bundle, strategy="full")
    base = cuda_optimizer_config({"kind": "adamw"})
    for bad, msg in (({"beta1": 1.0}, "betas"), ({"beta2": -0.1}, "betas"), ({"eps": 0.0}, "eps"),
                     ({"weight_decay": -1.0}, "weight_decay"), ({"amsgrad": 1}, "amsgrad")):
        with pytest.raises(RuntimeError, match=msg):
            tr.set_optimizer({**base, **bad})
    with pytest.raises(RuntimeError, match="soap: not built yet"):
        tr.set_optimizer(cuda_optimizer_config({"kind": "muon", "matrix": "soap"}))
    tr.set_optimizer(cuda_optimizer_config({"kind": "adam"}))  # the failed calls left the trainer usable
    _steps([tr], n=1, seed=0)
    with pytest.raises(RuntimeError, match="before the first step"):
        tr.set_optimizer(base)
