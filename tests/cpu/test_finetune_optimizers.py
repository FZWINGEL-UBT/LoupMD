"""CPU tests for the fine-tuning optimizers (``loupgym.finetune.optim``) and their CLI / backend checks."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from e3nn import o3

import loupgym
from loupgym.cli import build_parser
from loupgym.finetune.optim import (
    GroupedMuonAdam,
    build_optimizer,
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


@pytest.mark.parametrize("kw", [
    {"optimizer": "muon"}, {"optimizer": "adam"}, {"optimizer": {"kind": "muon", "matrix": "ns"}},
    {"optimizer_options": {"eps": 1e-6}},                     # the CUDA AdamW's constants are fixed
    {"optimizer_options": {"betas": [0.9, 0.99]}},
    {"optimizer_options": {"soap_every": 4}},                 # adamw has no SOAP options
    {"optimizer": "soap", "optimizer_options": {"cautious": "all"}},
    {"optimizer": "soap", "optimizer_options": {"soap_eig": "eigh"}},
    {"optimizer": "soap", "optimizer_options": {"muon_wd": 0.1}},
    {"optimizer": "soap", "optimizer_options": {"adam_rms": True}},
])
def test_cuda_backend_refuses_the_pytorch_only_optimizers(kw):
    with pytest.raises(InputError, match="backend='pytorch'"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", **kw)


@pytest.mark.parametrize("kw, expected", [
    ({}, {}),                                                              # the recipe decides
    ({"optimizer": "soap"}, {"optimizer": "soap"}),
    ({"optimizer": "soap", "optimizer_options": '{"soap_every": 4}'},
     {"optimizer": "soap", "optimizer_options": {"soap_every": 4}}),
    ({"optimizer_options": {"eps": 1e-8, "betas": [0.9, 0.999]}}, {}),  # the CUDA AdamW's own constants
    ({"optimizer_options": {"lr_scale_mode": 2}}, {"optimizer": "adamw", "optimizer_options": {"lr_scale_mode": 2}}),
    # the PyTorch recipe's names, translated; the keys PyTorch's soap ignores are dropped
    ({"optimizer": "soap", "optimizer_options": {"betas": [0.9, 0.95], "soap_betas": [0.99, 0.98], "eps": 1e-7,
                                                 "weight_decay": 0.01, "amsgrad": False, "cautious": "adam",
                                                 "soap_eig": "jacobi", "momentum": 0.9, "soap_max_dim": 64}},
     {"optimizer": "soap", "optimizer_options": {"adam_b1": 0.9, "adam_b2": 0.95, "soap_b1": 0.99, "soap_b2": 0.98,
                                                 "eps": 1e-7, "weight_decay": 0.01, "amsgrad": 0, "cautious": 1,
                                                 "soap_max_dim": 64}}),
    ({"optimizer": {"kind": "muon", "matrix": "soap", "soap_betas": [0.9, 0.9]}},
     {"optimizer": "soap", "optimizer_options": {"soap_b1": 0.9, "soap_b2": 0.9}}),
    ({"swa_epochs": 3, "swa_lr": 1e-5}, {"swa_epochs": 3, "swa_lr": 1e-5}),
    ({"cuda_options": {"recipe": "soap"}}, {"recipe": "soap"}),
])
def test_cuda_backend_takes_optimizer_and_swa_arguments(monkeypatch, kw, expected):
    from loupgym.finetune import cuda_backend

    seen = {}
    monkeypatch.setattr(cuda_backend, "finetune_cuda", lambda **k: seen.update(k) or "done")
    assert loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", **kw) == "done"
    keys = ("optimizer", "optimizer_options", "swa_epochs", "swa_lr", "recipe")
    assert {k: seen[k] for k in keys if k in seen} == expected


def test_cuda_backend_refuses_an_optimizer_given_twice():
    with pytest.raises(InputError, match="both as arguments and in cuda_options"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="cuda", optimizer="soap",
                         cuda_options={"optimizer": "adamw"})


def test_bad_swa_settings_are_refused_before_loading():
    with pytest.raises(InputError, match="swa_epochs"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="pytorch", swa_epochs=-1)
    with pytest.raises(InputError, match="swa_lr"):
        loupgym.finetune(model="mh1", train_data="missing.xyz", backend="pytorch", swa_epochs=2, swa_lr=0.0)
