"""Optimizer options of the CUDA fine-tune library: the explicit AdamW defaults against the implicit ones, and the SOAP
block engine against ``MuonAdam._soap``."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import CudaMaceTrainer, build_frame_graph, collate_graphs, soap_block_run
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


# ----------------------------------------------------------------------------------------- SOAP block engine (one stack)

_B2 = 0.95       # the default soap_betas[1]
_SCALE = 1e-4    # gradient scale of the fixtures (see _fixture)


def _L(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.float64)
    return (1 - _B2) * g @ g.transpose(0, 2, 1)


def _R(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.float64)
    return (1 - _B2) * g.transpose(0, 2, 1) @ g


def _fixture(b: int, m: int, n: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights w0 [b, m, n] and gradients [steps, b, m, n] (float32), the gradients at a fine-tune's scale.

    At the first refresh Q_L and Q_R are the singular vectors of G, so Q_L^T G Q_R is diagonal in exact arithmetic
    and the update divides its off-diagonal rounding noise by soap_eps. With unit gradients that noise moves a
    float64 update by about 1e-5; at 1e-4 it stays below float32 rounding, so a comparison sees the algorithm."""
    rng = np.random.default_rng(seed)
    w0 = (0.1 * rng.standard_normal((b, m, n))).astype(np.float32)
    return w0, (_SCALE * rng.standard_normal((steps, b, m, n))).astype(np.float32)


def _orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def _square_fixture(b: int, d: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Square full-rank gradients whose L and R have well-separated eigenvalues at every refresh of soap_every=2.

    G_t = A diag(s) B^T + 0.02 N_t (times the gradient scale) with fixed orthogonal A, B per matrix and s spread
    over [1, 12.75], so eigh's bases are unique up to sign; random G_t leave gaps of 1e-4 of the largest eigenvalue."""
    rng = np.random.default_rng(seed)
    w0 = (0.1 * rng.standard_normal((b, d, d))).astype(np.float32)
    A = np.stack([_orthogonal(rng, d) for _ in range(b)])
    B = np.stack([_orthogonal(rng, d) for _ in range(b)])
    core = (A * (1.0 + 0.25 * np.arange(d))) @ B.transpose(0, 2, 1)
    grads = (_SCALE * (core + 0.02 * rng.standard_normal((steps, b, d, d)))).astype(np.float32)
    L = R = 0.0
    for t, g in enumerate(grads, 1):
        L, R = _B2 * L + _L(g), _B2 * R + _R(g)
        if t % 2 == 1:
            for X in (L, R):
                e = np.linalg.eigvalsh(X)
                assert (np.diff(e, axis=-1) / e[..., -1:]).min() > 1e-3
    return w0, grads


def _muonadam_soap_ref(w0: np.ndarray, grads: np.ndarray, eig: str, dtype: str, soap_every: int,
                       lr: float) -> np.ndarray:
    """``MuonAdam._soap`` (torch, CUDA) on one parameter viewed as the block stack [b, m, n]: the final weights."""
    torch = pytest.importorskip("torch")
    from loupgym.fasttrain.muon import MuonAdam

    b, m, n = w0.shape
    p = torch.nn.Parameter(torch.tensor(w0, device="cuda"))
    opt = MuonAdam(None, [("w", p)], matrix="soap", soap_eig=eig, soap_dtype=dtype, soap_every=soap_every,
                   views=lambda _model, _name, t: [t.view(b, m, n)])
    for g in grads:
        opt.step({id(p): torch.tensor(g, device="cuda")}, lr)
    return p.detach().cpu().numpy()


@pytest.mark.parametrize("eig,dtype,tol", [("eigh", "float64", 1e-6), ("jacobi", "float64", 1e-6)])
def test_soap_block_matches_muonadam_square(eig, dtype, tol):
    w0, grads = _square_fixture(b=3, d=48, steps=5, seed=0)
    cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eig": eig, "soap_dtype": dtype,
                                 "soap_every": 2})
    w_cuda, _, _ = soap_block_run(w0, grads, cfg, lr=1e-3)
    w_ref = _muonadam_soap_ref(w0, grads, eig, dtype, soap_every=2, lr=1e-3)
    np.testing.assert_allclose(w_cuda - w0, w_ref - w0, rtol=tol, atol=tol * np.abs(w_ref - w0).max())


def test_soap_block_float32_within_torch_float32_error():
    """eigh in float32 against the float64 reference: CUDA may be off by twice what torch's own float32 run is.

    At the first refresh Q_L^T G Q_R is diagonal up to rounding, and dividing by soap_eps = 1e-8 amplifies the
    float32 noise into the update, so two float32 implementations cannot agree to a fixed tolerance. Measured on this
    fixture (5 steps, as a fraction of max|dw|): CUDA float32 vs torch float32 7.1e-3, torch float32 vs torch
    float64 3.5e-2."""
    w0, grads = _square_fixture(b=3, d=48, steps=5, seed=0)
    cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_dtype": "float32", "soap_every": 2})
    w_cuda, _, _ = soap_block_run(w0, grads, cfg, lr=1e-3)
    w_ref, w_t32 = (_muonadam_soap_ref(w0, grads, "eigh", dt, soap_every=2, lr=1e-3) for dt in ("float64", "float32"))
    d_cuda, d_ref, d_t32 = ((w - w0).astype(np.float64) for w in (w_cuda, w_ref, w_t32))
    err, scale = np.abs(d_cuda - d_ref).max(), np.abs(d_ref).max()
    bound = 2 * np.abs(d_t32 - d_ref).max() + 1e-12 * scale
    assert err <= bound, f"CUDA float32 off by {err / scale:.2e} of max|dw|, bound {bound / scale:.2e}"


def test_soap_block_nonsquare_steps_with_the_cuda_basis(monkeypatch):
    """A non-square block (96 x 160, eigh, float64) over two refreshes, with the CUDA bases put into the reference.

    The 160 side has a 64-fold zero eigenvalue at the first refresh, so eigh's basis there is not unique and the two
    eigensolvers need not agree on it. The reference therefore steps with the CUDA basis of each refresh in place of
    torch.linalg.eigh's, and the weight updates after every step must agree as in the square parity test (1e-6)."""
    torch = pytest.importorskip("torch")
    every, steps, lr = 2, 4, 1e-3
    w0, grads = _fixture(1, 96, 160, steps, seed=3)
    cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_every": every})
    runs = [soap_block_run(w0, grads[:k], cfg, lr=lr) for k in range(1, steps + 1)]  # bases after step k
    for k in range(1, steps + 1):
        bases = [Q for j, (_, QL, QR) in enumerate(runs[:k], 1) if (j - 1) % every == 0 for Q in (QL, QR)]
        monkeypatch.setattr(torch.linalg, "eigh", lambda A, q=bases: (None, torch.tensor(q.pop(0), device=A.device)))
        w_ref = _muonadam_soap_ref(w0, grads[:k], "eigh", "float64", soap_every=every, lr=lr)
        assert not bases  # the reference refreshed exactly where the CUDA run did
        np.testing.assert_allclose(runs[k - 1][0] - w0, w_ref - w0, rtol=1e-6,
                                   atol=1e-6 * np.abs(w_ref - w0).max())


def test_soap_block_basis_nonsquare_and_512():
    for (b, m, n) in [(2, 16, 40), (1, 512, 512)]:
        w0, grads = _fixture(b, m, n, steps=1, seed=1)
        cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap"})
        _, QL, QR = soap_block_run(w0, grads, cfg, lr=1e-3)
        for Q, Lm in ((QL, _L(grads[0])), (QR, _R(grads[0]))):
            D = Q.transpose(0, 2, 1) @ Lm @ Q
            off = D - np.einsum("kii->ki", D)[..., None] * np.eye(D.shape[-1])
            assert np.abs(off).max() < 1e-9 * np.abs(D).max()
            np.testing.assert_allclose(np.sort(np.einsum("kii->ki", D)), np.linalg.eigvalsh(Lm),
                                       atol=1e-9 * np.abs(Lm).max())


def test_soap_max_dim_keeps_identity_side():
    cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_max_dim": 32})
    _, QL, QR = soap_block_run(*_fixture(2, 16, 40, 1, 2), cfg, lr=1e-3)
    assert np.array_equal(QR, np.broadcast_to(np.eye(40), QR.shape)) and not np.allclose(QL, np.eye(16))


def test_jacobi_rejects_side_above_256():
    cfg = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eig": "jacobi"})
    with pytest.raises(RuntimeError, match="up to 256"):
        soap_block_run(*_fixture(1, 300, 300, 1, 0), cfg, lr=1e-3)


_CUSOLVER_CHILD = r"""
import json
import numpy as np
from loupgym.finetune.cuda_backend import soap_block_run
from loupgym.finetune.optim import cuda_optimizer_config

rng = np.random.default_rng(0)
w0, g = rng.standard_normal((1, 8, 8)).astype(np.float32), rng.standard_normal((1, 1, 8, 8)).astype(np.float32)
out = {"eigh_error": ""}
try:
    soap_block_run(w0, g, cuda_optimizer_config({"kind": "muon", "matrix": "soap"}), 1e-3)
except RuntimeError as e:
    out["eigh_error"] = str(e)
soap_block_run(w0, g, cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eig": "jacobi"}), 1e-3)
out["jacobi_ok"] = True
print("RESULT " + json.dumps(out))
"""


def test_missing_cusolver_gives_install_hint():
    """cuSOLVER is opened once per process, so the run without it is a subprocess of its own."""
    env = {**os.environ, "LOUP_CUSOLVER_LIB": "/nonexistent/libcusolver.so"}
    p = subprocess.run([sys.executable, "-c", _CUSOLVER_CHILD], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(next(x for x in p.stdout.splitlines() if x.startswith("RESULT "))[7:])
    assert "cuda-toolkit[cusolver]" in out["eigh_error"] and out["jacobi_ok"]
