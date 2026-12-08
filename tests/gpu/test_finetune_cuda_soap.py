"""Optimizer options of the CUDA fine-tune library: the explicit AdamW defaults against the implicit ones, the SOAP
block engine against ``MuonAdam._soap``, and the trainer's soap step against ``MuonAdam`` per learning-rate group."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from loupgym.finetune.cuda_backend import CudaMaceTrainer, build_frame_graph, collate_graphs, soap_block_run
from loupgym.finetune.optim import cuda_optimizer_config
from loupmd import ensure_loup_bundle
from loupmd.errors import InputError

from gpu_support import find_model, srtio3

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
    """A value the library refuses is an InputError (return code -2); a call after the first step is not."""
    tr = CudaMaceTrainer(sto_bundle, strategy="full")
    base = cuda_optimizer_config({"kind": "adamw"})
    for bad, msg in (({"beta1": 1.0}, "betas"), ({"beta2": -0.1}, "betas"), ({"eps": 0.0}, "eps"),
                     ({"weight_decay": -1.0}, "weight_decay"), ({"amsgrad": 1}, "amsgrad")):
        with pytest.raises(InputError, match=msg):
            tr.set_optimizer({**base, **bad})
    soap = cuda_optimizer_config(_SOAP)
    for bad, msg in (({"soap_every": 0}, "soap_every"), ({"soap_beta2": 1.0}, "soap_betas"),
                     ({"soap_eps": 0.0}, "soap_eps"), ({"soap_eps": math.inf}, "soap_eps"),
                     ({"muon_lr_mult": 0.0}, "muon_lr_mult"), ({"soap_max_dim": -1}, "soap_max_dim"),
                     ({"soap_jacobi": 1, "jacobi_tol": 0.0}, "LOUP_SOAP_TOL"),
                     ({"soap_jacobi": 1, "jacobi_sweeps": 0}, "jacobi_sweeps"), ({"soap_f64": 2}, "soap_f64"),
                     ({"cautious": 2}, "cautious"), ({"beta1": 1.0}, "betas")):
        with pytest.raises(InputError, match=msg):
            tr.set_optimizer({**soap, **bad})
    assert tr.soap_plan() == []
    tr.set_optimizer(soap)
    assert tr.soap_plan()
    tr.set_optimizer(cuda_optimizer_config({"kind": "adam"}))  # the failed calls left the trainer usable
    assert tr.soap_plan() == []
    with pytest.raises(RuntimeError, match="not soap"):
        tr.soap_stats()
    _steps([tr], n=1, seed=0)
    with pytest.raises(RuntimeError, match="before the first step") as late:
        tr.set_optimizer(base)
    assert not isinstance(late.value, InputError)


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
    with pytest.raises(InputError, match="up to 256"):
        soap_block_run(*_fixture(1, 300, 300, 1, 0), cfg, lr=1e-3)


# argv: a bundle. Runs eigh without cuSOLVER (LOUP_CUSOLVER_LIB names no file) on the block engine and on a trainer,
# then jacobi on both.
_CUSOLVER_CHILD = r"""
import json
import sys
import numpy as np
from loupgym.finetune.cuda_backend import CudaMaceTrainer, soap_block_run
from loupgym.finetune.optim import cuda_optimizer_config
from loupmd.errors import InputError

eigh = cuda_optimizer_config({"kind": "muon", "matrix": "soap"})
jacobi = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eig": "jacobi"})
rng = np.random.default_rng(0)
w0, g = rng.standard_normal((1, 8, 8)).astype(np.float32), rng.standard_normal((1, 1, 8, 8)).astype(np.float32)
tr = CudaMaceTrainer(sys.argv[1], strategy="full")
out = {}
for name, run in (("block", lambda: soap_block_run(w0, g, eigh, 1e-3)), ("trainer", lambda: tr.set_optimizer(eigh))):
    try:
        run()
        out[name] = None
    except InputError as e:
        out[name] = {"str": str(e), "next": e.next_step}
soap_block_run(w0, g, jacobi, 1e-3)
tr.set_optimizer(jacobi)
out["jacobi_ok"] = True
print("RESULT " + json.dumps(out))
"""


def test_missing_cusolver_gives_install_hint(sto_bundle):
    """cuSOLVER is opened once per process, so the run without it is a subprocess of its own. eigh is then refused with
    an InputError whose next step has the pip line and says to restart, on the block engine and on the trainer."""
    env = {**os.environ, "LOUP_CUSOLVER_LIB": "/nonexistent/libcusolver.so"}
    p = subprocess.run([sys.executable, "-c", _CUSOLVER_CHILD, str(sto_bundle)], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(next(x for x in p.stdout.splitlines() if x.startswith("RESULT "))[7:])
    for where in ("block", "trainer"):
        assert out[where] is not None, where
        assert "pip install 'cuda-toolkit[cusolver]==13.2.2'" in out[where]["next"] and "restart" in out[where]["next"]
        assert "/nonexistent/libcusolver.so" in out[where]["str"]
    assert out["jacobi_ok"]


# --------------------------------------------------------------------------------------------- SOAP in the trainer

_SOAP = {"kind": "muon", "matrix": "soap"}


@pytest.fixture(scope="module")
def mh1_bundle():
    return ensure_loup_bundle(find_model("mace-mh-1.model"), [3, 15, 16, 17])


def _soap_trainer(bundle: str, strategy: str = "full", **oc) -> CudaMaceTrainer:
    tr = CudaMaceTrainer(bundle, strategy=strategy)
    tr.set_optimizer(cuda_optimizer_config({**_SOAP, **oc}))
    return tr


def _is_head(name: str, n_layers: int) -> bool:
    """The readouts and the top layer's W_sc, prod_w and W_p train at lr_head (load_model_ft, mace_ft_bundle.cuh)."""
    layer, _, leaf = name.partition(".")
    return leaf.startswith("ro_") or (layer == f"L{n_layers - 1}" and leaf.startswith(("W_sc_", "prod_w", "W_p_")))


def _lr_scale(w0: np.ndarray) -> np.float32:
    """register_param's lr_scale from the pretrained values: rms / 0.1 below an rms of 0.1, else 1 (float32)."""
    rms = np.float32(np.sqrt(np.sum(w0.astype(np.float64) ** 2) / w0.size))
    return rms / np.float32(0.1) if np.float32(0.0) < rms < np.float32(0.1) else np.float32(1.0)


def _frozen_rows(tr: CudaMaceTrainer, bundle: str) -> dict[int, np.ndarray]:
    """Per trainable first_C0 tensor, the mask of its frozen elements: row s Jp + Jp - 1 of each species s."""
    from loupmd.export.bundle import read_bundle

    meta, _ = read_bundle(bundle)
    out = {}
    for i, name, n, t in tr.list_params():
        layer, _, leaf = name.partition(".")
        if t and leaf.startswith("first_C0_"):
            jp = int(meta[f"{layer}.J"]) - 1
            mask = np.zeros((tr.S * jp, n // (tr.S * jp)), dtype=bool)
            mask[jp - 1::jp] = True
            out[i] = mask.reshape(-1)
    return out


def _random_grads(tr: CudaMaceTrainer, seed: int, frozen: dict | None = None) -> dict[int, np.ndarray]:
    """Gradients at a fine-tune's scale (1e-4) for every trainable tensor; zero on the ``frozen`` masks."""
    rng = np.random.default_rng(100 + seed)
    out = {}
    for i, _, n, t in tr.list_params():
        if t and n > 0:
            g = (1e-4 * rng.standard_normal(n)).astype(np.float32)
            if frozen and i in frozen:
                g[frozen[i]] = 0.0
            out[i] = g
    return out


def _set_grads(tr: CudaMaceTrainer, grads: dict[int, np.ndarray]) -> None:
    for i, g in grads.items():
        tr.set_param(i, 1, g)


def _in_first_range(grads: dict, first: dict, plan: list) -> dict:
    """``grads`` with each non-square SOAP block moved into the range of the ``first`` step's block: rows (m < n)
    into the first block's row space, columns (m > n) into its column space.

    At the refresh the larger side's statistic (prod_w's R = G^T G: 128 x 128 of rank 29 or 13) has a zero eigenspace,
    whose basis is arbitrary: Jacobi rotates it by angles that rounding noise decides, so the library and torch end up
    with different bases there. A later gradient with components in that space then gets a basis-dependent update,
    since Adam's second moment is elementwise in the rotated basis. Inside the range both bases agree."""
    out = dict(grads)
    for p, b, m, n, off, sb, sm, sn in plan:
        if m == n:
            continue
        assert (off, sb, sm, sn) == (0, m * n, n, 1) and grads[p].size == b * m * n  # whole contiguous tensors
        g1 = first[p].reshape(b, m, n).astype(np.float64)
        g = grads[p].reshape(b, m, n).astype(np.float64)
        if m < n:
            vh = np.linalg.svd(g1, full_matrices=False)[2]          # [b, m, n]: the row space
            g = (g @ vh.transpose(0, 2, 1)) @ vh
        else:
            u = np.linalg.svd(g1, full_matrices=False)[0]           # [b, m, n]: the column space
            g = u @ (u.transpose(0, 2, 1) @ g)
        out[p] = g.astype(np.float32).reshape(-1)
    return out


class _Reference:
    """The trainer's soap step in PyTorch: GroupedMuonAdam's arrangement (one ``MuonAdam`` per (is_head, lr_scale)
    group, stepped with the group's rate) on torch copies of the trainable tensors, the SOAP views taken from
    ``soap_plan()`` with ``as_strided``, and the library's order around it: the global clip (norm of grad * lr_scale)
    on the total gradient first, the EMA after."""

    def __init__(self, tr: CudaMaceTrainer, oc: dict):
        torch = pytest.importorskip("torch")
        from loupgym.fasttrain.muon import MuonAdam

        self.torch = torch
        views: dict[int, list] = {}
        for p, b, m, n, off, sb, sm, sn in tr.soap_plan():
            views.setdefault(p, []).append(((b, m, n), (sb, sm, sn), off))

        def view_fn(_model, name, t):
            v = views.get(int(name))
            return None if v is None else [t.as_strided(*a) for a in v]

        self.w0, self.w, self.ema, self.scale = {}, {}, {}, {}
        groups: dict[tuple, list[int]] = {}
        for i, name, n, t in tr.list_params():
            if not t or n == 0:
                continue
            self.w0[i] = torch.tensor(tr.get_param(i, 0), device="cuda")
            self.w[i] = torch.nn.Parameter(self.w0[i].clone())
            self.ema[i] = self.w0[i].clone()
            self.scale[i] = _lr_scale(tr.get_param(i, 4))
            groups.setdefault((_is_head(name, tr.n_layers), self.scale[i]), []).append(i)
        c = cuda_optimizer_config({**_SOAP, **oc})
        kw = dict(matrix="soap", betas=tuple(oc.get("betas", (0.9, 0.999))), eps=oc.get("eps", 1e-8),
                  amsgrad=bool(c["amsgrad"]), cautious=oc.get("cautious", ""), muon_lr_mult=c["muon_lr_mult"],
                  soap_betas=(c["soap_beta1"], c["soap_beta2"]), soap_every=c["soap_every"], soap_eps=c["soap_eps"],
                  soap_dtype="float64" if c["soap_f64"] else "float32",
                  soap_eig="jacobi" if c["soap_jacobi"] else "eigh", soap_max_dim=c["soap_max_dim"], views=view_fn)
        self.parts = [(key, ids, MuonAdam(None, [(str(i), self.w[i]) for i in ids], **kw))
                      for key, ids in groups.items()]
        assert len(self.parts) >= 2 and any(k[0] for k, _, _ in self.parts) and not all(k[0] for k, _, _ in self.parts)

    def step(self, grads: dict, lr_head: float, lr_trunk: float, t: int, max_grad_norm: float = 0.0,
             ema_cap: float = 0.985) -> None:
        """``grads``: the total gradient, anchor term included."""
        torch = self.torch
        g = {i: torch.tensor(grads[i], device="cuda") for i in self.w}
        if max_grad_norm > 0.0:
            norm = math.sqrt(sum(float(((x.double() * float(self.scale[i])) ** 2).sum()) for i, x in g.items()))
            if norm > max_grad_norm:  # the library takes max_grad_norm as float32
                clip = float(np.float32(float(np.float32(max_grad_norm)) / (norm + 1e-12)))
                g = {i: x * clip for i, x in g.items()}
        with torch.no_grad():
            for (head, scale), ids, mo in self.parts:
                mo.step({id(self.w[i]): g[i] for i in ids}, float(np.float32(lr_head if head else lr_trunk) * scale))
            omd = float(np.float32(1.0 - min(ema_cap, (1.0 + t) / (10.0 + t))))
            for i, w in self.w.items():
                self.ema[i] -= omd * (self.ema[i] - w.detach())


def _assert_params_close(tr: CudaMaceTrainer, ref: _Reference, rtol: float, max_update_diff: float) -> None:
    """Values and EMAs within rtol (atol rtol * max|w|) of the reference, and per tensor the largest update difference
    max|dw_cuda - dw_ref| / max|dw_ref| (dw = w - w0) below ``max_update_diff``.

    The update check is the strict one: three steps move a tensor by ~1e-5..1e-4, while the value check allows
    ~1e-5 max|w| (~3e-6), i.e. update errors of a few percent."""
    bad, worst = [], (0.0, "none")
    names = {i: name for i, name, _, _ in tr.list_params()}
    for i, w in ref.w.items():
        w0 = ref.w0[i].cpu().numpy().astype(np.float64)
        for which, want in ((0, w.detach()), (2, ref.ema[i])):
            want, got = want.cpu().numpy(), tr.get_param(i, which)
            diff = np.abs(got.astype(np.float64) - want)
            if np.any(diff > rtol * np.abs(want) + rtol * np.abs(want).max()):
                bad.append(f"{names[i]} {'value' if which == 0 else 'EMA'}: max |diff| {diff.max():.3g}")
            if which == 0:
                rel = diff.max() / max(np.abs(want - w0).max(), 1e-30)
                worst = max(worst, (rel, names[i]))
    print(f"\n  largest update difference {worst[0]:.2e} of the tensor's largest update ({worst[1]})")
    if not worst[0] < max_update_diff:
        bad.append(f"largest update difference {worst[0]:.3g} ({worst[1]}) not below {max_update_diff:g}")
    assert not bad, bad


def _parity_steps(tr: CudaMaceTrainer, ref: _Reference, bundle: str, clip_anchor: bool) -> None:
    """Three steps at lr_head 1e-4 and lr_trunk 2.5e-5 on the library and the reference (see the test)."""
    frozen = _frozen_rows(tr, bundle)
    plan = tr.soap_plan()
    anchor_weight = 0.5 * tr.n_trainable if clip_anchor else 0.0
    coeff = np.float32(2.0) * np.float32(anchor_weight) / np.float32(tr.n_trainable)
    first = None
    for t in range(1, 4):
        grads = _random_grads(tr, seed=t, frozen=frozen)
        anchor = {i: coeff * (tr.get_param(i, 0) - tr.get_param(i, 4)) for i in grads}  # the library's; 0 at step 1
        total = {i: grads[i] + anchor[i] for i in grads}
        if first is None:
            first = total
        else:  # the total, anchor term included, in the first step's range: the gradient set is total - anchor
            total = _in_first_range(total, first, plan)
            grads = {i: total[i] - anchor[i] for i in grads}
            total = {i: grads[i] + anchor[i] for i in grads}
        clip = 0.0
        if clip_anchor:  # half the norm the step will see
            clip = 0.5 * math.sqrt(sum(float(np.sum((x.astype(np.float64) * float(ref.scale[i])) ** 2))
                                       for i, x in total.items()))
        _set_grads(tr, grads)
        tr.step(1e-4, 2.5e-5, max_grad_norm=clip, anchor_weight=anchor_weight, ema_decay_cap=0.985)
        ref.step(total, 1e-4, 2.5e-5, t, max_grad_norm=clip)


# max_update_diff: about 3x the measured largest update difference (deterministic across runs): 6.3e-3 (jacobi),
# 6.4e-4 (jacobi at soap_eps 1e-6), 2.2e-4 (eigh). soap_eps ignored (1e-8 in the 1e-6 case) or lr_scale left out
# of the SOAP rate gives far more (see the task 6 fix report).
@pytest.mark.parametrize("oc,clip_anchor,max_update_diff", [
    ({}, False, 2e-2),
    ({"muon_lr_mult": 0.5, "soap_eps": 1e-6}, False, 2e-3),  # applied once (the engine's), and honoured
    ({"amsgrad": True, "cautious": "adam", "betas": (0.8, 0.99)}, False, 2e-2),
    ({}, True, 2e-2),
    ({"soap_eig": "eigh"}, False, 1e-3),
], ids=["defaults", "lr_mult-soap_eps", "adam_options", "clip-anchor", "eigh"])
def test_soap_trainer_matches_muonadam(sto_bundle, oc, clip_anchor, max_update_diff):
    """Three steps at lr_head 1e-4 and lr_trunk 2.5e-5 (head and trunk groups of several lr_scale each) against the
    reference, one refresh (step 1); with clip_anchor the clip is active (half the norm) and the anchor term is as
    large as the gradient. Steps 2 and 3 keep prod_w's non-square blocks in the first step's range (_in_first_range).

    The reference gets the total gradient, with the anchor term computed from the library's values with the library's
    coefficient (2 anchor_weight / n_trainable). Its own w - w0 would carry float32 rounding (~1e-8 at coefficient 1,
    as large as soap_eps) into prod_w's zero eigenspace, whose basis is arbitrary.

    Jacobi's bound is looser: on near-degenerate eigenvalue pairs (relative gaps ~1e-4 for random gradients) the two
    Jacobi solvers stop at slightly different rotations (L1.W_up_0 is the worst tensor)."""
    oc = {"soap_eig": "jacobi", "soap_every": 100, **oc}
    tr = _soap_trainer(sto_bundle, **oc)
    ref = _Reference(tr, oc)
    _parity_steps(tr, ref, sto_bundle, clip_anchor)
    _assert_params_close(tr, ref, rtol=1e-5, max_update_diff=max_update_diff)


def test_soap_step_zeroes_gradients(sto_bundle):
    tr = _soap_trainer(sto_bundle)
    _set_grads(tr, _random_grads(tr, 0))
    tr.step(1e-4, 1e-4)
    assert all(not tr.get_param(i, 1).any() for i, _, _, t in tr.list_params() if t)


def test_soap_plan_only_trainable_tensors(sto_bundle):
    tr = _soap_trainer(sto_bundle, strategy="top")
    trainable = {i for i, _, _, t in tr.list_params() if t}
    frozen = {i: tr.get_param(i, 0) for i, _, _, t in tr.list_params() if not t}
    assert {p for p, *_ in tr.soap_plan()} <= trainable
    _set_grads(tr, _random_grads(tr, 0))
    tr.step(1e-4, 1e-4)
    for i, w in frozen.items():
        np.testing.assert_array_equal(tr.get_param(i, 0), w)


def test_soap_plan_follows_the_block_table(sto_bundle):
    """OMAT-0 medium (layer 0 first_hidden, kind 2; layer 1 kind 3): per-path W_lin blocks, per-species stacks, prod_w
    whole per species; layer 0's W_up and W_lin are never read (first_C0 stands in for them), so they stay with Adam."""
    tr = _soap_trainer(sto_bundle)
    names = {i: name for i, name, _, _ in tr.list_params()}
    plan = {names[p]: (b, m, n, off, sb, sm, sn) for p, b, m, n, off, sb, sm, sn in tr.soap_plan()}
    assert len(plan) == len(tr.soap_plan())  # one block stack per tensor
    assert plan["L1.W_lin_0"] == (2, 128, 128, 0, 128 * 128, 128, 1)       # path-major: [n_l3 C_x, lin_cols]
    assert plan["L1.W_lin_1"] == (3, 128, 128, 0, 128 * 128, 128, 1)
    assert plan["L0.W_skip_msg_2"] == (3, 128, 128, 0, 128 * 128, 128, 1)
    assert plan["L1.W_sc_0"] == (3, 128, 128, 0, 128 * 128, 128, 1)
    assert plan["L0.prod_w"] == (3, 29, 128, 0, 29 * 128, 128, 1)
    assert plan["L1.W_up_1"] == (1, 128, 128, 0, 128 * 128, 128, 1)
    assert not any(k.startswith(("L0.W_lin_", "L0.W_up_", "L0.first_C0_", "embedding")) or ".ro_" in k for k in plan)
    assert set(plan) >= {"L0.W_p_0", "L0.W_p_1", "L1.W_p_0", "L1.prod_w", "L1.W_up_0"}


def test_mh1_plan_counts(mh1_bundle):
    tr = CudaMaceTrainer(mh1_bundle, strategy="full")
    with pytest.raises(InputError, match="up to 256"):  # MH-1 has 512- and 2048-wide sides
        tr.set_optimizer(cuda_optimizer_config({**_SOAP, "soap_eig": "jacobi"}))
    tr.set_optimizer(cuda_optimizer_config({**_SOAP, "soap_eig": "jacobi", "soap_max_dim": 256}))  # cut: accepted
    assert tr.soap_stats()["unpreconditioned_sides"] > 0
    tr.set_optimizer(cuda_optimizer_config(_SOAP))
    plan = tr.soap_plan()
    ms = []
    for t in range(2):  # the refresh at step 1, then a step without one
        _set_grads(tr, _random_grads(tr, t))
        t0 = time.perf_counter()
        tr.step(1e-4, 1e-4)
        tr.get_param(0, 0)  # synchronises
        ms.append(1e3 * (time.perf_counter() - t0))
    s = tr.soap_stats()
    names = {i: name for i, name, _, _ in tr.list_params()}
    sides = sorted({max(m, n) for _, b, m, n, *_ in plan}, reverse=True)
    print(f"\nMH-1 soap plan: {len({p for p, *_ in plan})} tensors, {sum(b * m * n for _, b, m, n, *_ in plan)} "
          f"weights in {len(plan)} block stacks; state {s['state_bytes'] / 1e6:.1f} MB; unpreconditioned sides "
          f"{s['unpreconditioned_sides']}; refresh {s['last_refresh_ms']:.1f} ms ({s['refreshes']}); step with the "
          f"refresh {ms[0]:.1f} ms, without {ms[1]:.1f} ms; widest sides {sides[:4]}; {s}")
    print("  " + ", ".join(f"{names[p]} {b}x{m}x{n}" for p, b, m, n, *_ in plan))
    assert s["unpreconditioned_sides"] == 0 and any(max(m, n) == 512 for _, b, m, n, *_ in plan)
    assert s["refreshes"] == 1 and s["last_refresh_ms"] > 0.0
