"""Optimizers of the PyTorch fine-tuning backend, configured like a distillation recipe's ``optimizer`` block.

``kind`` is ``adamw`` (the default, unchanged behaviour), ``adam`` or ``muon``. ``muon`` is
:class:`loupgym.fasttrain.muon.MuonAdam`, the optimizer of the Loup-S recipes: its ``matrix`` rule (``ns``, ``rms``,
``normuon`` or ``soap``) updates the weight matrices of e3nn linears, tensor products, radial MLPs and symmetric
contractions, and Adam takes the rest. ``soap`` is shorthand for ``{"kind": "muon", "matrix": "soap"}``, as in
the ``soapNN`` recipes. The other keys are the recipe's: ``betas``, ``eps``, ``amsgrad``, ``weight_decay``
(AdamW/Adam), and ``momentum``, ``nesterov``, ``scale``, ``muon_lr_mult``, ``ns_steps``, ``ns_polish``, ``magma``,
``muon_wd``, ``adam_rms``, ``soap_betas``, ``soap_every``, ``soap_dtype``, ``soap_eig``, ``soap_max_dim``,
``normuon_beta``, ``cautious`` (``muon``).

Fine-tuning keeps separate learning rates for the readout head and the trunk, so ``muon`` runs one
:class:`MuonAdam` per parameter group, each stepped with its group's current learning rate.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from loupmd.errors import InputError   # torch is imported lazily: the cuda backend validates options torch-free

OPTIMIZERS = ("adamw", "adam", "muon", "soap")
_ADAM_KEYS = {"kind", "betas", "eps", "amsgrad", "weight_decay"}
_MUON_KEYS = _ADAM_KEYS | {
    "momentum", "nesterov", "scale", "muon_lr_mult", "ns_steps", "ns_polish", "magma", "muon_wd", "matrix",
    "adam_rms", "soap_betas", "soap_every", "soap_dtype", "soap_eig", "soap_max_dim", "normuon_beta", "cautious",
}


def optimizer_config(optimizer: str | Mapping[str, Any] | None = None, options: str | Mapping[str, Any] | None = None) -> dict:
    """The optimizer block from a name and/or a dict (or JSON text) of recipe keys; validated, ``soap`` expanded."""
    oc: dict = {}
    if isinstance(optimizer, Mapping):
        oc.update(optimizer)
    elif optimizer is not None:
        oc["kind"] = str(optimizer)
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except json.JSONDecodeError as exc:
            raise InputError(f"optimizer options are not valid JSON: {exc}") from exc
    if options:
        if not isinstance(options, Mapping):
            raise InputError("optimizer options must be a JSON object of recipe keys")
        oc.update(options)
    oc.setdefault("kind", "adamw")
    if oc["kind"] not in OPTIMIZERS:
        raise InputError(f"unknown optimizer {oc['kind']!r}; choose from {OPTIMIZERS}")
    if oc["kind"] == "soap":
        if oc.get("matrix", "soap") != "soap":
            raise InputError(f"optimizer 'soap' with matrix {oc['matrix']!r}: use kind 'muon' for other matrix rules")
        oc = {**oc, "kind": "muon", "matrix": "soap"}
    allowed = _MUON_KEYS if oc["kind"] == "muon" else _ADAM_KEYS
    unknown = set(oc) - allowed
    if unknown:
        raise InputError(f"optimizer {oc['kind']!r}: unknown keys {sorted(unknown)}")
    if oc["kind"] == "muon" and oc.get("matrix", "ns") not in ("ns", "rms", "soap", "normuon"):
        raise InputError(f"optimizer matrix {oc['matrix']!r}: ns, rms, soap or normuon")
    return oc


def finetune_matrix_views(model: nn.Module, name: str, t: torch.Tensor):
    """[b, m, n] views of ``t`` laid out like parameter ``name``, or None for an Adam update.

    The Loup-S rule (:func:`loupgym.fasttrain.muon.matrix_views`: the per-path blocks of e3nn's ``weight_views``,
    e3nn radial MLP layers and the symmetric contraction's ``weights_max``; embeddings, readouts and the small
    contraction weights stay with Adam), limited to weight tensors, plus the 2-D weights of plain ``nn.Linear``
    layers (the radial MLPs of newer foundation models)."""
    import torch.nn as nn
    from loupgym.fasttrain.muon import matrix_views

    leaf = name.rsplit(".", 1)[-1]
    if leaf not in ("weight", "weights_max"):
        return None
    views = matrix_views(model, name, t)
    if views is None and leaf == "weight" and t.dim() == 2 and "." in name \
            and not name.startswith(("node_embedding", "readouts")):
        if isinstance(model.get_submodule(name.rsplit(".", 1)[0]), nn.Linear):
            views = [t.unsqueeze(0)]
    return views


class GroupedMuonAdam:
    """One :class:`MuonAdam` per parameter group, with the ``param_groups`` / ``step`` / ``zero_grad`` surface the
    fine-tuning loop uses (each group's ``lr`` is read at every step)."""

    def __init__(self, model: nn.Module, param_groups: list[dict], named_trainable: list[tuple[str, nn.Parameter]],
                 oc: Mapping[str, Any]):
        from loupgym.fasttrain.muon import MuonAdam

        names = {id(p): n for n, p in named_trainable}
        self.param_groups = param_groups
        self.parts: list[MuonAdam] = []
        for grp in param_groups:
            named = [(names[id(p)], p) for p in grp["params"]]
            self.parts.append(MuonAdam(
                model, named, momentum=oc.get("momentum", 0.95), nesterov=oc.get("nesterov", True),
                scale=oc.get("scale", 0.2), muon_lr_mult=oc.get("muon_lr_mult", 1.0),
                betas=tuple(oc.get("betas", (0.9, 0.999))), eps=oc.get("eps", 1e-8), amsgrad=oc.get("amsgrad", False),
                ns_steps=oc.get("ns_steps", 5), ns_polish=oc.get("ns_polish", 0), magma=oc.get("magma", False),
                muon_wd=oc.get("muon_wd", 0.0), matrix=oc.get("matrix", "ns"), adam_rms=oc.get("adam_rms", False),
                soap_betas=tuple(oc.get("soap_betas", (0.95, 0.95))), soap_every=oc.get("soap_every", 10),
                soap_dtype=oc.get("soap_dtype", "float64"), soap_eig=oc.get("soap_eig", "eigh"),
                soap_max_dim=oc.get("soap_max_dim", 0), normuon_beta=oc.get("normuon_beta", 0.95),
                cautious=oc.get("cautious", ""), views=finetune_matrix_views,
            ))

    def describe(self) -> str:
        return "; ".join(mo.describe() for mo in self.parts)

    def step(self) -> None:
        import torch

        with torch.no_grad():
            for grp, mo in zip(self.param_groups, self.parts):
                grads = {id(p): (p.grad if p.grad is not None else torch.zeros_like(p)) for p in grp["params"]}
                mo.step(grads, float(grp["lr"]))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for grp in self.param_groups:
            for p in grp["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()


def build_optimizer(oc: Mapping[str, Any], model: nn.Module, param_groups: list[dict],
                    named_trainable: list[tuple[str, nn.Parameter]], lr: float):
    """The optimizer of ``oc`` (from :func:`optimizer_config`) over the fine-tuning parameter groups."""
    import torch

    kind = oc.get("kind", "adamw")
    if kind == "muon":
        return GroupedMuonAdam(model, param_groups, named_trainable, oc)
    kw = {"lr": float(lr), "betas": tuple(oc.get("betas", (0.9, 0.999))), "eps": float(oc.get("eps", 1e-8)),
          "amsgrad": bool(oc.get("amsgrad", False))}
    if kind == "adam":
        return torch.optim.Adam(param_groups, weight_decay=float(oc.get("weight_decay", 0.0)), **kw)
    return torch.optim.AdamW(param_groups, weight_decay=float(oc.get("weight_decay", 1e-6)), **kw)


def describe_optimizer(opt) -> str:
    if isinstance(opt, GroupedMuonAdam):
        return opt.describe()
    return f"{type(opt).__name__} on {sum(p.numel() for g in opt.param_groups for p in g['params'])} weights"
