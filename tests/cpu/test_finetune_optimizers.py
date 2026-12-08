"""CPU tests for the fine-tuning optimizers (``loupgym.finetune.optim``) and their CLI / backend checks."""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch
import torch.nn as nn
from e3nn import o3

import loupgym
from ase.build import bulk

from loupgym.cli import build_parser
from loupgym.finetune.cuda_backend import (
    W_EMA,
    W_LIVE,
    W_SWA,
    _eval_graphs_cuda,
    _stress_weight,
    build_frame_graph,
    collate_graphs,
)
from loupgym.finetune.optim import (
    GroupedMuonAdam,
    build_optimizer,
    cuda_optimizer_config,
    finetune_matrix_views,
    optimizer_config,
)
from loupmd.errors import InputError

IRREPS_IN = o3.Irreps("4x0e + 2x1o")
IRREPS_OUT = o3.Irreps("3x0e + 2x1o")


class _Toy(nn.Module):
    """An e3nn linear (flat weight, two paths), a plain radial-MLP-like layer, a readout and a scalar."""

    def __init__(self):
        super().__init__()
        self.lin = o3.Linear(IRREPS_IN, IRREPS_OUT)
        self.mlp = nn.Linear(5, 6)
        self.readouts = nn.ModuleList([o3.Linear("3x0e", "1x0e")])
        self.scale = nn.Parameter(torch.ones(3))

    def loss(self, x, z, y_lin, y_mlp, y_out):
        h = self.lin(x)
        out = self.readouts[0](h[:, :3] * self.scale)
        return ((h - y_lin) ** 2).mean() + ((self.mlp(z) - y_mlp) ** 2).mean() + ((out - y_out) ** 2).mean()


def test_optimizer_config_names_soap_and_recipe_keys():
    assert optimizer_config() == {"kind": "adamw"}
    assert optimizer_config("soap") == {"kind": "muon", "matrix": "soap"}
    oc = optimizer_config("soap", '{"soap_every": 5, "soap_betas": [0.9, 0.9]}')
    assert oc == {"kind": "muon", "matrix": "soap", "soap_every": 5, "soap_betas": [0.9, 0.9]}
    assert optimizer_config({"kind": "muon", "matrix": "ns", "muon_lr_mult": 1.5})["muon_lr_mult"] == 1.5
    assert optimizer_config("adam", {"betas": [0.9, 0.99]}) == {"kind": "adam", "betas": [0.9, 0.99]}
    with pytest.raises(InputError, match="unknown optimizer"):
        optimizer_config("lion")
    with pytest.raises(InputError, match="unknown keys"):
        optimizer_config("adamw", {"soap_every": 10})          # a matrix key without a matrix rule
    with pytest.raises(InputError, match="unknown keys"):
        optimizer_config("soap", {"soap_evry": 10})
    with pytest.raises(InputError, match="matrix"):
        optimizer_config({"kind": "muon", "matrix": "svd"})
    with pytest.raises(InputError, match="JSON"):
        optimizer_config("soap", "{soap_every: 10}")


def test_matrix_views_follow_e3nn_paths_and_share_storage():
    m = _Toy()
    views = finetune_matrix_views(m, "lin.weight", m.lin.weight.data)
    assert [tuple(v.shape) for v in views] == [(1, 4, 3), (1, 2, 2)]      # 0e -> 0e and 1o -> 1o paths
    before = m.lin.weight.data.clone()
    views[1].add_(1.0)                                                   # a view writes into the flat weight
    assert torch.equal(m.lin.weight.data[:12], before[:12])
    assert torch.equal(m.lin.weight.data[12:], before[12:] + 1.0)
    assert [tuple(v.shape) for v in finetune_matrix_views(m, "mlp.weight", m.mlp.weight.data)] == [(1, 6, 5)]
    for name, t in (("mlp.bias", m.mlp.bias), ("readouts.0.weight", m.readouts[0].weight), ("scale", m.scale)):
        assert finetune_matrix_views(m, name, t.data) is None, name


def _toy_problem(seed=0):
    torch.manual_seed(seed)
    m, teacher = _Toy(), _Toy()
    x, z = IRREPS_IN.randn(128, -1), torch.randn(128, 5)
    with torch.no_grad():
        y_lin, y_mlp = teacher.lin(x), teacher.mlp(z)
        y_out = teacher.readouts[0](y_lin[:, :3])
    return m, (x, z, y_lin, y_mlp, y_out)


def _train(m, opt, data, steps=60):
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        m.loss(*data).backward()
        opt.step()
    with torch.no_grad():
        return float(m.loss(*data))


@pytest.mark.parametrize("name", ["soap", "muon", "adam", "adamw"])
def test_each_optimizer_fits_the_toy_and_keeps_group_learning_rates(name):
    m, data = _toy_problem()
    named = [(n, p) for n, p in m.named_parameters()]
    body = [(n, p) for n, p in named if not n.startswith("readouts.")]
    head = [(n, p) for n, p in named if n.startswith("readouts.")]
    lr = 3e-2
    groups = [{"params": [p for _, p in body], "lr": lr, "base_lr": lr},
              {"params": [p for _, p in head], "lr": 0.0, "base_lr": 0.0}]
    opt = build_optimizer(optimizer_config(name), m, groups, body + head, lr)
    head0 = [p.detach().clone() for _, p in head]
    with torch.no_grad():
        loss0 = float(m.loss(*data))
    loss1 = _train(m, opt, data, steps=120)      # 7.5 -> 0.25 (Adam/AdamW), 0.30 (SOAP), 1.3 (Muon)
    assert loss1 < 0.25 * loss0, (name, loss0, loss1)
    for p, p0 in zip((p for _, p in head), head0):
        assert torch.equal(p.detach(), p0), "a group at lr 0 must not move"
    if name in ("soap", "muon"):
        assert isinstance(opt, GroupedMuonAdam)
        matrix = "soap" if name == "soap" else "ns"
        assert opt.describe().startswith(f"{matrix} on 2 tensors")       # lin.weight and mlp.weight


def test_soap_group_of_matrices_only():
    m, data = _toy_problem(1)
    named = [("lin.weight", m.lin.weight), ("mlp.weight", m.mlp.weight)]
    for _, p in m.named_parameters():
        p.requires_grad_(False)
    for _, p in named:
        p.requires_grad_(True)
    groups = [{"params": [p for _, p in named], "lr": 1e-2, "base_lr": 1e-2}]
    opt = build_optimizer(optimizer_config("soap", {"soap_every": 5}), m, groups, named, 1e-2)
    assert opt.parts[0].adam is None
    with torch.no_grad():
        loss0 = float(m.loss(*data))
    assert _train(m, opt, data, steps=40) < loss0


def test_cli_finetune_optimizer_and_swa_flags():
    parser = build_parser()
    args = parser.parse_args([
        "finetune", "--model", "mh1", "--head", "matpes_r2scan", "--train", "a.xyz", "--backend", "pytorch",
        "--optimizer", "soap", "--optimizer-options", '{"soap_every": 5}', "--swa-epochs", "100",
        "--swa-lr", "1e-5", "--lr", "1e-4",
    ])
    assert args.optimizer == "soap"
    assert args.optimizer_options == '{"soap_every": 5}'
    assert args.swa_epochs == 100 and args.swa_lr == 1e-5
    defaults = parser.parse_args(["finetune", "--model", "omat0-small", "--train", "a.xyz"])
    assert defaults.optimizer == "adamw" and defaults.optimizer_options is None
    assert defaults.swa_epochs == 0 and defaults.swa_lr is None
    with pytest.raises(SystemExit):
        parser.parse_args(["finetune", "--model", "omat0-small", "--train", "a.xyz", "--optimizer", "lion"])


def test_stress_weight_rule():
    assert _stress_weight(None, True, False) == 10.0 and _stress_weight(None, False, False) == 0.0
    assert _stress_weight(None, True, True) == 0.0 and _stress_weight(5.0, False, False) == 0.0
    assert _stress_weight(5.0, True, False) == 5.0 and _stress_weight(0.0, True, True) == 0.0
    with pytest.raises(InputError):
        _stress_weight(5.0, True, True)
    with pytest.raises(InputError, match="stress_weight"):
        _stress_weight(-1.0, True, False)


def _graph(periodic: bool, stress: bool) -> dict:
    """A small Cu frame's graph (no GPU)."""
    at = _periodic_frame([1.0, 2.0, 3.0, 0.4, 0.5, 0.6] if stress else None)
    at.pbc = periodic
    return build_frame_graph(at, {29: 0}, 5.0)


def test_collate_marks_mixed_batch_without_stress():
    g1, g2 = _graph(periodic=True, stress=True), _graph(periodic=False, stress=False)
    assert collate_graphs([g1])["has_stress"] and not collate_graphs([g1, g2])["has_stress"]
    assert g1["periodic"] and not g2["periodic"]   # g2 is padded into a periodic box for the engine


class _FakeTrainer:
    """``eval_batch_s`` of a trainer that predicts the references, the stresses shifted by ``ds`` eV/A^3."""

    def __init__(self, has_lr: int = 0, ds: float = 1e-3):
        self.has_lr, self.ds, self.calls = has_lr, ds, []

    def eval_batch_s(self, batch, weights=W_LIVE, stress=False):
        self.calls.append((weights, stress))
        s = batch["S_ref"] + self.ds if stress else None
        return batch["E_ref"].copy(), batch["F_ref"].reshape(-1, 3).copy(), s


def test_eval_graphs_reports_stress_rmse_in_gpa_only_for_batches_with_stress():
    g = _graph(periodic=True, stress=True)
    tr = _FakeTrainer()
    sc = _eval_graphs_cuda(tr, [g, g, g], batch_size=2, weights=W_SWA)
    assert sc["s_gpa"] == pytest.approx(1e-3 * 160.2176634) and sc["f_mev"] == 0.0 and sc["e_mev"] == 0.0
    assert tr.calls == [(W_SWA, True), (W_SWA, True)]
    tr = _FakeTrainer()
    assert _eval_graphs_cuda(tr, [g, _graph(periodic=False, stress=False)], use_ema=True)["s_gpa"] is None
    assert tr.calls == [(W_EMA, False)]
    tr = _FakeTrainer(has_lr=1)
    assert _eval_graphs_cuda(tr, [g])["s_gpa"] is None and tr.calls == [(W_LIVE, False)]


@pytest.mark.parametrize("kw", [{"optimizer": "muon"}, {"optimizer": "muon", "optimizer_options": {"matrix": "rms"}}])
def test_cuda_backend_refuses_muon_rules(kw):
    with pytest.raises(InputError, match="backend='pytorch'"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", **kw)


def _capture_cuda_call(monkeypatch) -> dict:
    from loupgym.finetune import cuda_backend

    seen = {}
    monkeypatch.setattr(cuda_backend, "finetune_cuda", lambda **kw: seen.update(kw))
    return seen


def test_core_passes_the_cuda_options_through(monkeypatch):
    seen = _capture_cuda_call(monkeypatch)
    loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", lr=1e-4)
    assert seen["optimizer"] is None and seen["swa_epochs"] == 0 and seen["stress_weight"] is None
    assert seen["optimizer_block"] == {"kind": "adamw"}
    seen = _capture_cuda_call(monkeypatch)
    loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", lr=1e-4, optimizer="soap",
                     optimizer_options={"soap_every": 5}, swa_epochs=3, stress_weight=2.0)
    assert seen["optimizer"] == cuda_optimizer_config(optimizer_config("soap", {"soap_every": 5}))
    assert seen["optimizer"]["kind"] == "soap" and seen["optimizer"]["soap_every"] == 5
    # report.json's "optimizer" is this block on both backends
    assert seen["optimizer_block"] == optimizer_config("soap", {"soap_every": 5})
    assert seen["swa_epochs"] == 3 and seen["swa_lr"] == pytest.approx(1e-5) and seen["stress_weight"] == 2.0


class _OptLib:
    """The two calls of ``CudaMaceTrainer.set_optimizer`` into the library: a fixed return code and message."""

    def __init__(self, rc: int, msg: str):
        self.rc, self.msg = rc, msg

    def mace_ft_set_optimizer(self, handle, cfg):
        return self.rc

    def mace_ft_last_error(self, handle):
        return self.msg.encode()


def test_set_optimizer_turns_refused_options_and_missing_cusolver_into_input_error(monkeypatch):
    """Return code -2 (an option the library cannot run) and -3 (no cuSOLVER) are InputErrors, which the CLI prints
    without a traceback; -1 stays a RuntimeError."""
    from loupgym.finetune import cuda_backend
    from loupmd.errors import LoupError

    monkeypatch.setattr(cuda_backend, "ensure_cusolver", lambda: None)
    tr = object.__new__(cuda_backend.CudaMaceTrainer)
    tr._h = None
    jacobi = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eig": "jacobi"})
    tr._lib = _OptLib(-2, "SOAP: soap_eig='jacobi' handles sides up to 256 (a side here is 512 wide)")
    with pytest.raises(InputError, match="up to 256") as refused:
        tr.set_optimizer(jacobi)
    assert isinstance(refused.value, LoupError)
    tr._lib = _OptLib(-3, "cuSOLVER (libcusolver) was not found")
    with pytest.raises(InputError, match="cuSOLVER") as missing:
        tr.set_optimizer(cuda_optimizer_config({"kind": "muon", "matrix": "soap"}))
    assert "pip install 'cuda-toolkit[cusolver]==13.2.2'" in missing.value.next_step
    assert "restart" in missing.value.next_step and "jacobi" in missing.value.next_step
    tr._lib = _OptLib(-1, "out of memory")
    with pytest.raises(RuntimeError, match="mace_ft_set_optimizer failed: out of memory") as other:
        tr.set_optimizer(jacobi)
    assert not isinstance(other.value, InputError)


def _subparser_help(name: str) -> str:
    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    return sub.choices[name].format_help()


def test_cli_help_no_longer_says_pytorch_only():
    h = build_parser().format_help() + _subparser_help("finetune")
    assert "soap" in h and "(--backend pytorch)" not in h


def test_bad_swa_settings_are_refused_before_loading():
    with pytest.raises(InputError, match="swa_epochs"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="pytorch", swa_epochs=-1)
    with pytest.raises(InputError, match="swa_lr"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="pytorch", swa_epochs=2, swa_lr=0.0)


def _periodic_frame(stress):
    at = bulk("Cu", "fcc", a=3.6, cubic=True)
    if stress is not None:
        at.info["REF_stress"] = stress
    return at


def test_build_frame_graph_reads_voigt_and_full_stress_and_skips_unreadable():
    full = np.array([[1.0, 0.6, 0.5], [0.6, 2.0, 0.4], [0.5, 0.4, 3.0]])
    voigt = [1.0, 2.0, 3.0, 0.4, 0.5, 0.6]  # xx yy zz yz xz xy
    for raw in (voigt, full, full.ravel()):
        g = build_frame_graph(_periodic_frame(raw), {29: 0}, 5.0)
        assert g["has_stress"]
        np.testing.assert_allclose(g["S_ref"], full)
    for raw in ([1.0, 2.0, 3.0], None):  # malformed, absent: the frame has no stress, building does not fail
        g = build_frame_graph(_periodic_frame(raw), {29: 0}, 5.0)
        assert not g["has_stress"] and g["S_ref"] is None
    open_frame = _periodic_frame(voigt)
    open_frame.pbc = False
    assert not build_frame_graph(open_frame, {29: 0}, 5.0)["has_stress"]
    batch = collate_graphs([build_frame_graph(_periodic_frame(voigt), {29: 0}, 5.0),
                            build_frame_graph(_periodic_frame(None), {29: 0}, 5.0)])
    assert not batch["has_stress"]
    np.testing.assert_allclose(batch["S_ref"][:9], full.ravel())
    assert not batch["S_ref"][9:].any()


@pytest.mark.parametrize("oc,kind", [({"kind": "adamw"}, "adamw"), ({"kind": "adam"}, "adam"),
    ({"kind": "muon", "matrix": "soap"}, "soap"),
    ({"kind": "muon", "matrix": "soap", "soap_eig": "jacobi", "soap_dtype": "float32"}, "soap")])
def test_cuda_validator_accepts(oc, kind):
    c = cuda_optimizer_config(oc)
    assert c["kind"] == kind
    if kind == "soap" and "soap_eig" not in oc:
        assert (c["soap_f64"], c["soap_jacobi"], c["soap_every"], c["soap_max_dim"]) == (1, 0, 10, 0)


@pytest.mark.parametrize("oc", [{"kind": "muon"}, {"kind": "muon", "matrix": "rms"},
    {"kind": "muon", "matrix": "normuon"}, {"kind": "adamw", "amsgrad": True},
    {"kind": "adam", "weight_decay": 1e-4}, {"kind": "muon", "matrix": "soap", "adam_rms": True}])
def test_cuda_validator_rejects(oc):
    with pytest.raises(InputError):
        cuda_optimizer_config(oc)


def test_cuda_validator_soap_ignores_muon_keys_and_maps_cautious():
    c = cuda_optimizer_config({"kind": "muon", "matrix": "soap", "muon_wd": 0.1, "momentum": 0.9, "cautious": "all"})
    assert c["cautious"] == 1 and c["kind"] == "soap"


def test_soap_eps_reaches_both_backends():
    """soap_eps is a recipe key MuonAdam honours: the CUDA config carries it, GroupedMuonAdam passes it on."""
    assert cuda_optimizer_config({"kind": "muon", "matrix": "soap"})["soap_eps"] == 1e-8
    assert cuda_optimizer_config(optimizer_config("soap", {"soap_eps": 1e-6}))["soap_eps"] == 1e-6
    for bad in (0.0, -1e-8, float("inf"), float("nan")):
        with pytest.raises(InputError, match="soap_eps"):
            cuda_optimizer_config({"kind": "muon", "matrix": "soap", "soap_eps": bad})
    model = _Toy()
    named = list(model.named_parameters())
    opt = build_optimizer(optimizer_config("soap", {"soap_eps": 1e-6}), model,
                          [{"params": [p for _, p in named], "lr": 1e-3}], named, 1e-3)
    assert [mo.soap_eps for mo in opt.parts] == [1e-6]


def test_ensure_cusolver_takes_the_loader_path_then_the_nvidia_wheel(tmp_path, monkeypatch):
    """The layout of cuda-toolkit[cusolver] 13.2: ``site-packages/nvidia/cu13/lib/libcusolver.so.12``. The library opens
    cuSOLVER by name, so a wheel's file is preloaded with RTLD_GLOBAL; LOUP_CUSOLVER_LIB comes before both."""
    import ctypes
    import importlib.util
    import types

    from loupgym.finetune import cuda_backend

    lib = tmp_path / "nvidia" / "cu13" / "lib"
    lib.mkdir(parents=True)
    (lib / "libcusolver.so.12").write_bytes(b"")
    wheel = str(lib / "libcusolver.so.12")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: types.SimpleNamespace(
        submodule_search_locations=[str(tmp_path / "nvidia")]) if name == "nvidia" else None)
    tried, on_loader_path = [], set()

    def fake_cdll(path, mode=0):  # nothing is opened: names load only when "on the loader path"
        tried.append((path, mode))
        if "/" not in path and path not in on_loader_path:
            raise OSError(f"{path}: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.delenv("LOUP_CUSOLVER_LIB", raising=False)
    g = ctypes.RTLD_GLOBAL
    assert cuda_backend.ensure_cusolver() == wheel
    assert tried == [("libcusolver.so.12", g), ("libcusolver.so.13", g), (wheel, g)]
    tried.clear()
    on_loader_path.add("libcusolver.so.12")
    assert cuda_backend.ensure_cusolver() == "libcusolver.so.12" and tried == [("libcusolver.so.12", g)]
    tried.clear()
    monkeypatch.setenv("LOUP_CUSOLVER_LIB", "/own/libcusolver.so")
    assert cuda_backend.ensure_cusolver() == "/own/libcusolver.so" and not tried
    monkeypatch.delenv("LOUP_CUSOLVER_LIB")
    on_loader_path.clear()
    (lib / "libcusolver.so.12").unlink()
    assert cuda_backend.ensure_cusolver() is None
