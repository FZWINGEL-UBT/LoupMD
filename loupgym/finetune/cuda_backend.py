"""Pure-CUDA foundation MACE fine-tuning backend (``libloupmd_ft.so``) — zero PyTorch in training or inference."""
from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from loupmd import _core, models
from loupmd.bundles import ensure_loup_bundle
from loupmd.errors import InputError, ModelElementError
from .._lib import find_native_lib, load_native_cdll
from ..data import _pad_nonperiodic_for_engine, load_frames_input, normalize_frame


def _find_ft_library() -> Path:
    return find_native_lib(
        "libloupmd_ft.so",
        env_var="LOUP_FT_LIB",
        make_target="mace-ft-lib",
        auto_build=False,
    )


_LIB_CACHE = None


def _load_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = load_native_cdll(_find_ft_library())
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_f = ctypes.c_float
    c_d = ctypes.c_double
    c_p = ctypes.c_void_p
    c_cp = ctypes.c_char_p
    c_ip = ctypes.POINTER(c_i)
    c_i64p = ctypes.POINTER(c_i64)
    c_fp = ctypes.POINTER(c_f)
    c_dp = ctypes.POINTER(c_d)

    lib.mace_ft_create.argtypes = [c_cp, c_cp, c_i, c_cp, c_i]
    lib.mace_ft_create.restype = c_p
    lib.mace_ft_destroy.argtypes = [c_p]
    lib.mace_ft_destroy.restype = None
    lib.mace_ft_info.argtypes = [c_p, c_ip, c_ip, c_ip, c_ip, c_i64p, c_i64p, c_dp]
    lib.mace_ft_info.restype = c_i
    lib.mace_ft_set_e0.argtypes = [c_p, c_dp]
    lib.mace_ft_set_e0.restype = c_i
    lib.mace_ft_get_e0.argtypes = [c_p, c_dp]
    lib.mace_ft_get_e0.restype = c_i
    lib.mace_ft_eval_batch.argtypes = [
        c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_i, c_dp, c_fp
    ]
    lib.mace_ft_eval_batch.restype = c_i
    lib.mace_ft_zero_grad.argtypes = [c_p]
    lib.mace_ft_zero_grad.restype = c_i
    lib.mace_ft_backward_batch.argtypes = [
        c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_dp, c_fp, c_f, c_f, c_f, c_dp
    ]
    lib.mace_ft_backward_batch.restype = c_i
    lib.mace_ft_step.argtypes = [c_p, c_f, c_f, c_f, c_f, c_f]
    lib.mace_ft_step.restype = c_i
    lib.mace_ft_save.argtypes = [c_p, c_cp, c_i]
    lib.mace_ft_save.restype = c_i
    lib.mace_ft_param_meta.argtypes = [c_p, c_i, c_cp, c_i, c_i64p, c_ip]
    lib.mace_ft_param_meta.restype = c_i
    lib.mace_ft_param_get_elem.argtypes = [c_p, c_i, c_i64, c_fp, c_fp]
    lib.mace_ft_param_get_elem.restype = c_i
    lib.mace_ft_param_set_elem.argtypes = [c_p, c_i, c_i64, c_f]
    lib.mace_ft_param_set_elem.restype = c_i
    lib.mace_ft_last_error.argtypes = [c_p]
    lib.mace_ft_last_error.restype = c_cp
    # Stress loss, per-frame weights, whole-tensor access (ft-stress-weights). Older libraries lack them.
    if hasattr(lib, "mace_ft_backward_batch2"):
        lib.mace_ft_eval_batch2.argtypes = [
            c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_i, c_dp, c_fp, c_dp
        ]
        lib.mace_ft_eval_batch2.restype = c_i
        lib.mace_ft_backward_batch2.argtypes = [
            c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_dp, c_fp, c_dp, c_fp,
            c_f, c_f, c_f, c_f, c_dp, c_dp
        ]
        lib.mace_ft_backward_batch2.restype = c_i
        lib.mace_ft_param_get.argtypes = [c_p, c_i, c_fp, c_fp]
        lib.mace_ft_param_get.restype = c_i
        lib.mace_ft_param_set.argtypes = [c_p, c_i, c_fp]
        lib.mace_ft_param_set.restype = c_i
    if hasattr(lib, "mace_ft_set_optimizer"):
        lib.mace_ft_set_optimizer.argtypes = [c_p, c_i, c_dp, c_i]
        lib.mace_ft_set_optimizer.restype = c_i
        lib.mace_ft_optimizer_info.argtypes = [c_p, c_i64p]
        lib.mace_ft_optimizer_info.restype = c_i
    if hasattr(lib, "mace_ft_optimizer_time"):
        lib.mace_ft_optimizer_time.argtypes = [c_p, c_dp, c_i64p]
        lib.mace_ft_optimizer_time.restype = c_i
    if hasattr(lib, "mace_ft_soap_block"):
        lib.mace_ft_last_grad_norm.argtypes = [c_p]
        lib.mace_ft_last_grad_norm.restype = c_d
        lib.mace_ft_soap_block.argtypes = [c_p, c_i, c_i64p, c_fp, c_fp, c_fp, c_fp, c_fp]
        lib.mace_ft_soap_block.restype = c_i
        lib.mace_ft_param_set_grad.argtypes = [c_p, c_i, c_fp]
        lib.mace_ft_param_set_grad.restype = c_i

    _LIB_CACHE = lib
    return lib


def build_frame_graph(atoms: Atoms, z_to_sp: dict[int, int], r_max: float) -> dict:
    """Pre-compute directed edge list (vec = pos[rcv] - pos[snd] + shift) matching libloupmd.so.

    Also carries the reference stress ``REF_stress`` (3x3 or Voigt-6, eV/A^3, ASE sign) of a periodic frame
    (``has_S``) and the frame weight ``distill_weight`` (default 1)."""
    a, padded = _pad_nonperiodic_for_engine(atoms, r_max + 1.0)
    sp = np.array([z_to_sp[int(z)] for z in a.numbers], dtype=np.int32)
    snd, rcv, D = neighbor_list("ijD", a, float(r_max))
    snd = np.asarray(snd, dtype=np.int32)
    rcv = np.asarray(rcv, dtype=np.int32)
    D = np.asarray(D, dtype=np.float64)
    if len(snd) > 0:
        dist = np.linalg.norm(D, axis=1)
        mask = dist < float(r_max) - 1e-6
        snd, rcv, D, dist = snd[mask], rcv[mask], D[mask], dist[mask]
        vl = np.empty((len(snd), 4), dtype=np.float32)
        vl[:, :3] = D.astype(np.float32)
        vl[:, 3] = dist.astype(np.float32)
    else:
        vl = np.zeros((0, 4), dtype=np.float32)
    e_ref = float(atoms.info.get("REF_energy", 0.0))
    f_ref = np.asarray(atoms.arrays.get("REF_forces", np.zeros((len(a), 3))), dtype=np.float32).reshape(-1, 3)
    w = float(atoms.info.get("distill_weight", 1.0))
    s_ref = np.zeros(9, dtype=np.float64)
    has_s = False
    raw_s = atoms.info.get("REF_stress")
    if raw_s is not None and not padded and all(bool(p) for p in atoms.pbc):
        s = np.asarray(raw_s, dtype=np.float64).reshape(-1)
        if s.size == 6:  # ASE Voigt order xx yy zz yz xz xy
            xx, yy, zz, yz, xz, xy = s
            s = np.array([xx, xy, xz, xy, yy, yz, xz, yz, zz])
        if s.size == 9 and np.all(np.isfinite(s)):
            s_ref = s.copy()
            has_s = True
    return {
        "S_ref": s_ref,
        "has_S": has_s,
        "N": len(a),
        "species": sp,
        "senders": snd,
        "receivers": rcv,
        "vec_len": vl,
        "pos64": np.ascontiguousarray(a.positions, dtype=np.float64),
        "cell": np.ascontiguousarray(a.cell.array, dtype=np.float64),
        "E_ref": e_ref,
        "F_ref": np.ascontiguousarray(f_ref, dtype=np.float32),
        "weight": w,
        "atoms": a,
    }


def collate_graphs(graphs: Sequence[dict]) -> dict:
    G = len(graphs)
    N = sum(g["N"] for g in graphs)
    E = sum(len(g["senders"]) for g in graphs)
    species = np.empty(N, dtype=np.int32)
    atom_graph = np.empty(N, dtype=np.int32)
    graph_natoms = np.empty(G, dtype=np.int32)
    graph_w = np.empty(G, dtype=np.float32)
    senders = np.empty(E, dtype=np.int32)
    receivers = np.empty(E, dtype=np.int32)
    vec_len = np.empty((E, 4), dtype=np.float32)
    pos64 = np.empty((N, 3), dtype=np.float64)
    cells = np.empty((G, 3, 3), dtype=np.float64)
    E_ref = np.empty(G, dtype=np.float64)
    F_ref = np.empty((N, 3), dtype=np.float32)
    S_ref = np.zeros((G, 9), dtype=np.float64)
    S_mask = np.zeros(G, dtype=np.float32)

    a_off = 0
    e_off = 0
    for gi, g in enumerate(graphs):
        n = g["N"]
        e = len(g["senders"])
        species[a_off : a_off + n] = g["species"]
        atom_graph[a_off : a_off + n] = gi
        graph_natoms[gi] = n
        graph_w[gi] = g["weight"]
        pos64[a_off : a_off + n] = g["pos64"]
        cells[gi] = g["cell"]
        E_ref[gi] = g["E_ref"]
        F_ref[a_off : a_off + n] = g["F_ref"]
        if g.get("has_S", False):
            S_ref[gi] = g["S_ref"]
            S_mask[gi] = 1.0
        if e > 0:
            senders[e_off : e_off + e] = g["senders"] + a_off
            receivers[e_off : e_off + e] = g["receivers"] + a_off
            vec_len[e_off : e_off + e] = g["vec_len"]
        a_off += n
        e_off += e

    return {
        "G": G,
        "N": N,
        "E": E,
        "species": np.ascontiguousarray(species),
        "atom_graph": np.ascontiguousarray(atom_graph),
        "graph_natoms": np.ascontiguousarray(graph_natoms),
        "graph_w": np.ascontiguousarray(graph_w),
        "senders": np.ascontiguousarray(senders),
        "receivers": np.ascontiguousarray(receivers),
        "vec_len": np.ascontiguousarray(vec_len.reshape(-1)),
        "pos64": np.ascontiguousarray(pos64.reshape(-1)),
        "cells": np.ascontiguousarray(cells.reshape(-1)),
        "E_ref": np.ascontiguousarray(E_ref),
        "F_ref": np.ascontiguousarray(F_ref.reshape(-1)),
        "S_ref": np.ascontiguousarray(S_ref.reshape(-1)),
        "S_mask": np.ascontiguousarray(S_mask),
    }


def _ptr_i(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _ptr_f(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_d(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class CudaMaceTrainer:
    """Thin ctypes wrapper around ``libloupmd_ft.so`` (zero PyTorch)."""

    def __init__(self, bundle_path: str | Path, strategy: str = "full", device: int = 0):
        self._lib = _load_lib()
        err = ctypes.create_string_buffer(1024)
        self._h = self._lib.mace_ft_create(str(bundle_path).encode(), strategy.encode(), int(device), err, 1024)
        if not self._h:
            raise RuntimeError(f"mace_ft_create failed: {err.value.decode()}")
        S, nL, has_lr, nP = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        tr_el, tot_el = ctypes.c_int64(), ctypes.c_int64()
        rmax = ctypes.c_double()
        self._lib.mace_ft_info(
            self._h, ctypes.byref(S), ctypes.byref(nL), ctypes.byref(has_lr), ctypes.byref(nP),
            ctypes.byref(tr_el), ctypes.byref(tot_el), ctypes.byref(rmax),
        )
        self.S = S.value
        self.n_layers = nL.value
        self.has_lr = has_lr.value
        self.n_params = nP.value
        self.n_trainable = tr_el.value
        self.n_total = tot_el.value
        self.r_max = rmax.value

    def close(self):
        if getattr(self, "_h", None):
            self._lib.mace_ft_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def _err(self) -> str:
        return self._lib.mace_ft_last_error(self._h).decode()

    def get_e0(self) -> np.ndarray:
        out = np.zeros(self.S, dtype=np.float64)
        if self._lib.mace_ft_get_e0(self._h, _ptr_d(out)) != 0:
            raise RuntimeError(self._err())
        return out

    def set_e0(self, e0: np.ndarray) -> None:
        arr = np.ascontiguousarray(e0, dtype=np.float64)
        if self._lib.mace_ft_set_e0(self._h, _ptr_d(arr)) != 0:
            raise RuntimeError(self._err())

    def _need_v2(self, what: str) -> None:
        if not hasattr(self._lib, "mace_ft_backward_batch2"):
            raise RuntimeError(f"{what} needs a libloupmd_ft.so with mace_ft_backward_batch2 (rebuild: make mace-ft-lib)")

    def eval_batch(self, batch: dict, use_ema: bool = False, compute_stress: bool = False):
        """Energies [G] (eV), forces [N, 3] (eV/A) and, with ``compute_stress``, stresses [G, 3, 3] (eV/A^3, ASE
        sign; 0 for frames without a cell). Returns ``(E, F)`` or ``(E, F, S)``."""
        E_out = np.zeros(batch["G"], dtype=np.float64)
        F_out = np.zeros(batch["N"] * 3, dtype=np.float32)
        if compute_stress:
            self._need_v2("stress")
            S_out = np.zeros(batch["G"] * 9, dtype=np.float64)
            rc = self._lib.mace_ft_eval_batch2(
                self._h, batch["G"], batch["N"], batch["E"],
                _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
                _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
                _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
                int(use_ema), _ptr_d(E_out), _ptr_f(F_out), _ptr_d(S_out),
            )
            if rc != 0:
                raise RuntimeError(f"mace_ft_eval_batch2 failed: {self._err()}")
            return E_out, F_out.reshape(batch["N"], 3), S_out.reshape(batch["G"], 3, 3)
        rc = self._lib.mace_ft_eval_batch(
            self._h, batch["G"], batch["N"], batch["E"],
            _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
            _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
            _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
            int(use_ema), _ptr_d(E_out), _ptr_f(F_out),
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_eval_batch failed: {self._err()}")
        return E_out, F_out.reshape(batch["N"], 3)

    def zero_grad(self) -> None:
        if self._lib.mace_ft_zero_grad(self._h) != 0:
            raise RuntimeError(self._err())

    def backward_batch(self, batch: dict, w_e: float, w_f: float, inv_accum: float = 1.0, w_s: float = 0.0,
                       return_terms: bool = False):
        """Accumulate d(loss)/dW of one batch; returns the loss (or ``(loss, (L_E, L_F, L_S))``).

        loss = w_e/G sum_g w_g (dE_g/N_g)^2 + w_f/(3N) sum_i w_g(i) |dF_i|^2 + w_s/G sum_g w_g s_g mean(dS_g^2),
        w_g = ``graph_w`` (frame weights), s_g = ``S_mask`` (1 where the frame has a stress label); E in eV, F in
        eV/A, S in eV/A^3."""
        if w_s > 0.0 or return_terms:
            self._need_v2("the stress loss")
            loss = ctypes.c_double()
            terms = np.zeros(3, dtype=np.float64)
            S_ref = batch.get("S_ref")
            S_mask = batch.get("S_mask")
            if S_ref is None:
                S_ref = np.zeros(9 * batch["G"], dtype=np.float64)
                S_mask = np.zeros(batch["G"], dtype=np.float32)
            rc = self._lib.mace_ft_backward_batch2(
                self._h, batch["G"], batch["N"], batch["E"],
                _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
                _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
                _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
                _ptr_d(batch["E_ref"]), _ptr_f(batch["F_ref"]), _ptr_d(S_ref), _ptr_f(S_mask),
                float(w_e), float(w_f), float(w_s), float(inv_accum), ctypes.byref(loss), _ptr_d(terms),
            )
            if rc != 0:
                raise RuntimeError(f"mace_ft_backward_batch2 failed: {self._err()}")
            return (float(loss.value), tuple(float(t) for t in terms)) if return_terms else float(loss.value)
        loss = ctypes.c_double()
        rc = self._lib.mace_ft_backward_batch(
            self._h, batch["G"], batch["N"], batch["E"],
            _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
            _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
            _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
            _ptr_d(batch["E_ref"]), _ptr_f(batch["F_ref"]),
            float(w_e), float(w_f), float(inv_accum), ctypes.byref(loss),
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_backward_batch failed: {self._err()}")
        return float(loss.value)

    def step(self, lr_head: float, lr_trunk: float, max_grad_norm: float = 10.0,
             anchor_weight: float = 1e-2, ema_decay_cap: float = 0.985) -> None:
        rc = self._lib.mace_ft_step(
            self._h, float(lr_head), float(lr_trunk), float(max_grad_norm), float(anchor_weight), float(ema_decay_cap)
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_step failed: {self._err()}")

    def save(self, out_path: str | Path, use_ema: bool = True) -> None:
        rc = self._lib.mace_ft_save(self._h, str(out_path).encode(), int(use_ema))
        if rc != 0:
            raise RuntimeError(f"mace_ft_save failed: {self._err()}")

    def list_params(self) -> list[tuple[int, str, int, bool]]:
        out = []
        buf = ctypes.create_string_buffer(256)
        num = ctypes.c_int64()
        tr = ctypes.c_int()
        for i in range(self.n_params):
            self._lib.mace_ft_param_meta(self._h, i, buf, 256, ctypes.byref(num), ctypes.byref(tr))
            out.append((i, buf.value.decode(), int(num.value), bool(tr.value)))
        return out

    def get_param_elem(self, idx: int, elem: int) -> tuple[float, float]:
        v, g = ctypes.c_float(), ctypes.c_float()
        if self._lib.mace_ft_param_get_elem(self._h, idx, int(elem), ctypes.byref(v), ctypes.byref(g)) != 0:
            raise RuntimeError(self._err())
        return float(v.value), float(g.value)

    def set_param_elem(self, idx: int, elem: int, val: float) -> None:
        if self._lib.mace_ft_param_set_elem(self._h, idx, int(elem), float(val)) != 0:
            raise RuntimeError(self._err())

    def get_param(self, idx: int, numel: int) -> tuple[np.ndarray, np.ndarray]:
        """Whole tensor ``idx``: (values, gradients) as float32 arrays."""
        self._need_v2("get_param")
        v = np.zeros(numel, dtype=np.float32)
        g = np.zeros(numel, dtype=np.float32)
        if self._lib.mace_ft_param_get(self._h, idx, _ptr_f(v), _ptr_f(g)) != 0:
            raise RuntimeError(self._err())
        return v, g

    def set_param(self, idx: int, val: np.ndarray) -> None:
        self._need_v2("set_param")
        arr = np.ascontiguousarray(val, dtype=np.float32)
        if self._lib.mace_ft_param_set(self._h, idx, _ptr_f(arr)) != 0:
            raise RuntimeError(self._err())

    @property
    def supports_stress(self) -> bool:
        """True when this library computes stresses and the model has no long-range (PolarLR) part."""
        return hasattr(self._lib, "mace_ft_backward_batch2") and not self.has_lr

    def set_optimizer(self, kind: str = "adamw", **cfg) -> None:
        """Choose the optimizer before the first step: ``"adamw"`` (the original scale-invariant AdamW) or ``"soap"``
        (blocked SOAP on the weight matrices + cautious AMSGrad-Adam on the rest). Options (``_OPT_KEYS``): soap_b1,
        soap_b2, adam_b1, adam_b2, eps, weight_decay, soap_every, soap_max_dim, sweeps_warm, sweeps_cold,
        soap_lr_mult, cautious, amsgrad, lr_scale_mode (0: rms/0.1 capped at 1, 1: rms, 2: none), min_soap_side.
        Only lr_scale_mode applies to ``"adamw"``."""
        if not hasattr(self._lib, "mace_ft_set_optimizer"):
            if kind == "adamw" and not cfg:
                return
            raise RuntimeError("set_optimizer needs a libloupmd_ft.so with mace_ft_set_optimizer (rebuild)")
        unknown = set(cfg) - set(_OPT_KEYS)
        if unknown:
            raise InputError(f"unknown optimizer options {sorted(unknown)}; known: {list(_OPT_KEYS)}")
        kinds = {"adamw": 0, "soap": 1}
        if kind not in kinds:
            raise InputError(f"optimizer must be 'adamw' or 'soap', got {kind!r}")
        vals = np.array([float(cfg.get(k, d)) for k, d in _OPT_KEYS.items()], dtype=np.float64)
        if self._lib.mace_ft_set_optimizer(self._h, kinds[kind], _ptr_d(vals), len(vals)) != 0:
            raise RuntimeError(f"mace_ft_set_optimizer failed: {self._err()}")

    def optimizer_info(self) -> dict:
        out = np.zeros(8, dtype=np.int64)
        if not hasattr(self._lib, "mace_ft_optimizer_info"):
            return {}
        self._lib.mace_ft_optimizer_info(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        keys = ("soap_tensors", "adam_tensors", "soap_blocks", "workspace_floats", "extra_state_floats", "max_block_side",
                "preconditioned_sides", "kind")
        return {k: int(v) for k, v in zip(keys, out)}

    def optimizer_time(self) -> tuple[float, int] | None:
        """GPU time of the optimizer steps so far (ms, summed) and their number; None with an older library."""
        if not hasattr(self._lib, "mace_ft_optimizer_time"):
            return None
        ms, n = ctypes.c_double(), ctypes.c_int64()
        if self._lib.mace_ft_optimizer_time(self._h, ctypes.byref(ms), ctypes.byref(n)) != 0:
            raise RuntimeError(f"mace_ft_optimizer_time failed: {self._err()}")
        return float(ms.value), int(n.value)

    def last_grad_norm(self) -> float:
        """The global gradient norm the last optimizer step clipped (diagnostics)."""
        return float(self._lib.mace_ft_last_grad_norm(self._h))

    def soap_block(self, k: int) -> dict:
        """SOAP block ``k`` (diagnostics): meta data and, for the rotated sides, statistics L/R and bases Q."""
        meta = np.zeros(8, dtype=np.int64)
        mp = meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if self._lib.mace_ft_soap_block(self._h, int(k), mp, None, None, None, None, None) != 0:
            raise RuntimeError(f"mace_ft_soap_block failed: {self._err()}")
        param, off, m, n, pm, pn, xi, xj = (int(x) for x in meta)
        Lm = np.zeros((m, m), np.float32) if pm else None
        Qm = np.zeros((m, m), np.float32) if pm else None
        Rn = np.zeros((n, n), np.float32) if pn else None
        Qn = np.zeros((n, n), np.float32) if pn else None
        V = np.zeros((m, n), np.float32)

        def ptr(a):
            return None if a is None else _ptr_f(a)

        if self._lib.mace_ft_soap_block(self._h, int(k), mp, ptr(Lm), ptr(Qm), ptr(Rn), ptr(Qn), _ptr_f(V)) != 0:
            raise RuntimeError(f"mace_ft_soap_block failed: {self._err()}")
        return dict(param=param, off=off, m=m, n=n, pm=pm, pn=pn, xi=xi, xj=xj, Lm=Lm, Qm=Qm, Rn=Rn, Qn=Qn, V=V)

    def set_grad(self, idx: int, g: np.ndarray) -> None:
        """Overwrite tensor ``idx``'s gradient (tests drive the optimizer with chosen gradients)."""
        arr = np.ascontiguousarray(g, dtype=np.float32)
        if self._lib.mace_ft_param_set_grad(self._h, int(idx), _ptr_f(arr)) != 0:
            raise RuntimeError(f"mace_ft_param_set_grad failed: {self._err()}")


# libloupmd_ft.so optimizer options, in the order of mace_ft_set_optimizer's cfg array, with their defaults.
_OPT_KEYS = {
    "soap_b1": 0.995, "soap_b2": 0.995, "adam_b1": 0.9, "adam_b2": 0.99, "eps": 1e-8, "weight_decay": 0.0,
    "soap_every": 10, "soap_max_dim": 128, "sweeps_warm": 4, "sweeps_cold": 30, "soap_lr_mult": 1.5,
    "cautious": 1, "amsgrad": 1, "lr_scale_mode": 0, "min_soap_side": 4, "clip_norm_mode": 0,
    "soap_split": 1,
}


GPA_PER_EV_A3 = 160.21766208


class _SwaAverage:
    """The SWA running mean (float64, host) of a trainer's trained tensors, one snapshot per ``add``."""

    def __init__(self, tr: CudaMaceTrainer):
        self.tr = tr
        self.params = [(i, n) for i, _, n, t in tr.list_params() if t]
        self.mean: list[np.ndarray] | None = None
        self.n = 0

    def add(self) -> None:
        cur = [self.tr.get_param(i, n)[0].astype(np.float64) for i, n in self.params]
        self.n += 1
        if self.mean is None:
            self.mean = cur
        else:
            for a, c in zip(self.mean, cur):
                a += (c - a) / self.n

    def swap_in(self, vals: list[np.ndarray] | None = None) -> list[np.ndarray]:
        """Put ``vals`` (default: the mean) into the trained tensors; returns what was there."""
        old = []
        for (i, n), v in zip(self.params, self.mean if vals is None else vals):
            old.append(self.tr.get_param(i, n)[0])
            self.tr.set_param(i, v.astype(np.float32))
        return old


def _bundle_species(path) -> list[int]:
    """Atomic numbers of a .loup bundle in species order (its ``Z`` metadata), [] if absent."""
    from loupmd.export.bundle import read_bundle

    meta, _ = read_bundle(path)
    raw = meta.get("Z", "")
    return [int(x) for x in str(raw).split(",") if x.strip()]


def _eval_graphs_cuda(tr: CudaMaceTrainer, graphs: Sequence[dict], batch_size: int = 4, use_ema: bool = False,
                      loss_weights: tuple[float, float, float] | None = None, with_stress: bool | None = None,
                      return_preds: bool = False) -> dict:
    """Validation metrics: force RMSE (meV/A), energy RMSE and mean error (meV/atom) and, for frames with a stress
    label, stress RMSE (GPa) and mean pressure error (GPa, -tr(dS)/3). ``loss_weights`` = (w_e, w_f, w_s) adds the
    unweighted validation loss of ft_mh1.py: w_e mean(dE/N)^2 + w_f sum|dF|^2/(3 N_at) + w_s mean(dS^2), S in eV/A^3."""
    if not graphs:
        return {"f_mev": 0.0, "e_mev": 0.0, "s_gpa": None}
    stress = tr.supports_stress if with_stress is None else bool(with_stress)
    stress = stress and any(g.get("has_S", False) for g in graphs)
    df2, nat, de, ds2, dp = 0.0, 0, [], [], []
    preds = []
    for s0 in range(0, len(graphs), batch_size):
        sub = graphs[s0 : s0 + batch_size]
        b = collate_graphs(sub)
        if stress:
            ep, fp, sp = tr.eval_batch(b, use_ema=use_ema, compute_stress=True)
        else:
            (ep, fp), sp = tr.eval_batch(b, use_ema=use_ema), None
        off = 0
        for g_i, g in enumerate(sub):
            n = g["N"]
            df = fp[off : off + n].astype(np.float64) - g["F_ref"].astype(np.float64)
            df2 += float((df**2).sum())
            nat += n
            de.append((float(ep[g_i]) - g["E_ref"]) / max(1, n))
            s_pred = None if sp is None else sp[g_i]
            if s_pred is not None and g.get("has_S", False):
                d = s_pred - g["S_ref"].reshape(3, 3)
                ds2.append(float((d**2).mean()))
                dp.append(float(-np.trace(d) / 3.0 * GPA_PER_EV_A3))
            if return_preds:
                preds.append({"E": float(ep[g_i]), "F": fp[off : off + n].copy(),
                              "S": None if s_pred is None else np.asarray(s_pred).copy()})
            off += n
    de_a = np.asarray(de)
    out = {
        "f_mev": float(math.sqrt(df2 / (3 * max(1, nat))) * 1000.0),
        "e_mev": float(np.sqrt(np.mean(de_a**2)) * 1000.0),
        "e_mean_mev": float(np.mean(de_a) * 1000.0),
        "s_gpa": float(math.sqrt(np.mean(ds2)) * GPA_PER_EV_A3) if ds2 else None,
        "p_mean_gpa": float(np.mean(dp)) if dp else None,
    }
    out["s_rmse_gpa"] = out["s_gpa"]
    if loss_weights is not None:
        w_e, w_f, w_s = loss_weights
        out["loss"] = float(w_e * np.mean(de_a**2) + w_f * df2 / (3 * max(1, nat)) + (w_s * np.mean(ds2) if ds2 else 0.0))
    if return_preds:
        out["preds"] = preds
    return out


def _fit_e0_cuda(tr: CudaMaceTrainer, graphs: Sequence[dict], batch_size: int = 4, use_ema: bool = False,
                 mode: str = "counts", rel_cut: float = 1e-6) -> np.ndarray:
    """Shift the per-species E0 by a least-squares fit of the energy residuals (reference minus model); returns the
    shift per species (eV per atom).

    ``mode="counts"``: total-energy residuals on species counts (``np.linalg.lstsq``, the original behaviour).
    ``mode="fractions"``: per-atom residuals on composition fractions with a truncated SVD (directions with singular
    value < ``rel_cut`` * max dropped), as NaMOCl4's ft_mh1.py does; the right choice when the training compositions
    do not span every species independently."""
    if not graphs:
        return np.zeros(tr.S)
    S = tr.S
    A = np.zeros((len(graphs), S), dtype=np.float64)
    y = np.zeros(len(graphs), dtype=np.float64)
    for s0 in range(0, len(graphs), batch_size):
        sub = graphs[s0 : s0 + batch_size]
        b = collate_graphs(sub)
        ep, _ = tr.eval_batch(b, use_ema=use_ema)
        for g_i, g in enumerate(sub):
            k = s0 + g_i
            y[k] = g["E_ref"] - float(ep[g_i])
            for sp in g["species"]:
                A[k, int(sp)] += 1.0
    if mode == "counts":
        de0, *_ = np.linalg.lstsq(A, y, rcond=None)
    elif mode == "fractions":
        n = A.sum(axis=1, keepdims=True)
        Af, yf = A / n, y / n[:, 0]
        U, sv, Vt = np.linalg.svd(Af, full_matrices=False)
        keep = sv >= float(rel_cut) * sv.max()
        de0 = Vt[keep].T @ ((U[:, keep].T @ yf) / sv[keep])
    else:
        raise InputError(f"e0_fit must be 'counts' or 'fractions', got {mode!r}")
    tr.set_e0(tr.get_e0() + de0)
    return de0


def _lr_mult(schedule: str, epochs: int, pos: float, lr: float, lr_final: float) -> float:
    """Learning-rate multiplier at training position ``pos`` (epochs done, fractional; the epoch ``ep`` schedules
    are evaluated at its end, pos = ep).

    ``cosine``: the original per-epoch warm-up (0.2 -> 1 over max(1, min(5, E//8)) epochs) and cosine to 0.05.
    ``cosine_final``: the same warm-up, cosine to ``lr_final``. ``loupt``: the Loup-T student recipe, piecewise linear
    per step: 0.05 at 0, 1 at epoch 2, 0.12 at the tail start max(E-10, floor(0.85 E)), ``lr_final`` at E."""
    f_final = float(lr_final) / float(lr) if lr > 0 else 0.0
    if schedule in ("cosine", "cosine_final"):
        ep = max(1, int(math.ceil(pos)))
        warm = max(1, min(5, epochs // 8))
        if ep <= warm:
            return 0.2 + 0.8 * (ep / warm)
        frac = min(1.0, (ep - warm) / max(1, epochs - warm))
        floor = 0.05 if schedule == "cosine" else f_final
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))
    if schedule == "loupt":
        tail = max(epochs - 10, int(math.floor(0.85 * epochs)))
        peak_at = min(2.0, max(0.5, tail - 0.5))
        pts = [(0.0, 0.05), (peak_at, 1.0), (float(max(tail, peak_at)), 0.12), (float(epochs), f_final)]
        x = min(max(pos, 0.0), float(epochs))
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if x <= x1:
                return y0 if x1 <= x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return f_final
    raise InputError(f"schedule must be 'cosine', 'cosine_final' or 'loupt', got {schedule!r}")


class _FrameSampler:
    """Loss-proportional frame sampling (the Loup-T strain recipe): each epoch draws ``m`` = steps x batch frames, a
    fraction ``uniform`` from a shuffled pass and the rest with probability proportional to score^power, where the
    score is a smoothed per-frame training loss. Every step's loss is multiplied by an importance factor
    mean_j((1/n)/p_j)^is_beta normalised to mean 1 over the epoch, so the expected gradient stays close to uniform."""

    def __init__(self, n: int, rng, power: float = 2.0, uniform: float = 0.5, is_beta: float = 0.5,
                 smooth: float = 0.5):
        self.n, self.rng = n, rng
        self.power, self.uniform, self.is_beta, self.smooth = float(power), float(uniform), float(is_beta), float(smooth)
        self.score = np.ones(n)
        self.seen = np.zeros(n, dtype=bool)

    def epoch(self, bs: int) -> tuple[list[np.ndarray], np.ndarray]:
        n = self.n
        steps = max(1, math.ceil(n / bs))
        m = steps * bs
        w = np.power(np.maximum(self.score, 1e-12), self.power)
        w = w / w.sum()
        p = self.uniform / n + (1.0 - self.uniform) * w
        k = int(round(self.uniform * m))
        uni = np.concatenate([self.rng.permutation(n) for _ in range(math.ceil(max(k, 1) / n))])[:k]
        rest = self.rng.choice(n, size=m - k, replace=True, p=w) if m > k else np.zeros(0, dtype=int)
        idx = self.rng.permutation(np.concatenate([uni, rest]).astype(int))
        batches = [idx[s * bs : (s + 1) * bs] for s in range(steps)]
        fac = np.array([np.mean(((1.0 / n) / p[b]) ** self.is_beta) for b in batches])
        fac = fac / fac.mean()
        return batches, fac

    def update(self, batches: Sequence[np.ndarray], losses: Sequence[float], fac: np.ndarray) -> None:
        per = np.zeros(self.n)
        cnt = np.zeros(self.n)
        for b, l, f in zip(batches, losses, fac):
            per[b] += float(l) / max(float(f), 1e-12)
            cnt[b] += 1.0
        hit = cnt > 0
        if not hit.any():
            return
        rel = np.zeros(self.n)
        rel[hit] = per[hit] / cnt[hit]
        rel[hit] /= max(rel[hit].mean(), 1e-30)
        first = hit & ~self.seen
        again = hit & self.seen
        self.score[first] = rel[first]
        self.score[again] = self.smooth * self.score[again] + (1.0 - self.smooth) * rel[again]
        self.seen |= hit


# Fine-tuning recipes of the pure-CUDA backend (keyword defaults; explicit arguments win). "legacy" is the original
# loop; "soap" is the recipe adopted from the screen recorded in docs/loupgym/finetune.md.
CUDA_RECIPES = {
    "legacy": {},
    # SOAP on 128-wide tiles of every weight matrix (both sides rotated), the Loup-T student's batch-4 betas
    # (0.995^4 ~ 0.98 for the bases and the SOAP moments, Adam 0.85 / 0.961), refresh every 8 steps, no lr multiplier;
    # peak lr 5e-4 with the warm-up + cosine schedule (MH-1 / NaMOCl4 round 0, batch 4)
    "soap": {
        "optimizer": "soap",
        "optimizer_options": {"soap_every": 8, "soap_max_dim": 128, "soap_split": 1, "soap_b1": 0.98, "soap_b2": 0.98,
                              "adam_b1": 0.85, "adam_b2": 0.961, "soap_lr_mult": 1.0, "lr_scale_mode": 0,
                              "clip_norm_mode": 0},
        "schedule": "cosine",
        "lr": 5e-4,
    },
}


def finetune_cuda(
    *,
    model: str | Path,
    train_data,
    valid_data=None,
    test_data=None,
    replay_data=None,
    output: str | Path = "./finetune_out",
    head: str | None = None,
    checkpoint: str | Path | None = None,
    sha256: str | None = None,
    trusted: bool = False,
    download: bool = False,
    strategy: str = "auto",
    epochs: int = 30,
    lr: float | None = None,
    trunk_lr_mult: float = 0.25,
    anchor_weight: float = 1e-2,
    replay_weight: float = 0.25,
    energy_weight: float = 1.0,
    force_weight: float = 100.0,
    stress_weight: float | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    keep_e0: bool = False,
    charge: int | None = None,
    spin_multiplicity: int | None = None,
    energy_key: str | None = None,
    forces_key: str | None = None,
    stress_key: str | None = None,
    verify: bool = True,
    device: int = 0,
    seed: int = 42,
    verbose: bool = True,
    recipe: str = "legacy",
    frame_weight_key: str | None = "frame_weight",
    train_weights: Sequence[float] | None = None,
    replay_weights: Sequence[float] | None = None,
    replay_group_key: str = "replay_group",
    replay_group_weights: dict | None = None,
    e0_fit: str = "counts",
    e0_rel_cut: float = 1e-6,
    replay_e0_shift: bool = True,
    energy_tail_boost: float = 20.0,
    tail_start: float = 0.8,
    tail_weights: dict | None = None,
    best_metric: str = "val_f",
    eval_every: int | None = None,
    max_grad_norm: float = 10.0,
    ema_decay_cap: float = 0.985,
    optimizer: str | None = None,
    optimizer_options: dict | None = None,
    schedule: str | None = None,
    lr_final: float | None = None,
    frame_sampling: bool | dict = False,
    keep_best: bool = True,
    swa_epochs: int = 0,
    swa_lr: float | None = None,
):
    """100% pure-CUDA foundation MACE fine-tuning (zero PyTorch in the training loop).

    Loss per batch: energy_weight/G sum_g w_g (dE_g/N_g)^2 + force_weight/(3N) sum_i w_g(i) |dF_i|^2
    + stress_weight/G sum_g w_g s_g mean(dS_g^2) (S in eV/A^3, s_g = 1 for periodic frames with a stress label)
    + anchor_weight mean((W - W0)^2).

    Frame weights w_g: training frames take ``train_weights[i]`` or their ``info[frame_weight_key]`` (default 1);
    replay frames take ``replay_weights[i]``, else ``replay_group_weights[info[replay_group_key]]``, else
    ``info[frame_weight_key]``, else ``replay_weight``. ``stress_weight=None`` means 10 when every training frame has
    a stress label and the model has no PolarLR part, else 0. ``recipe`` sets defaults for optimizer, optimizer_options,
    schedule and lr_final (``CUDA_RECIPES``); explicit arguments win. ``swa_epochs`` > 0 adds the SWA stage of the
    PyTorch backend after ``epochs``: constant ``swa_lr`` (default ``lr / 10``, head/trunk ratio kept), the tail's
    loss weights (instead of in the last part of ``epochs``), and the trained weights averaged at the end of every SWA
    epoch; the average is the result. See docs/loupgym/finetune.md."""
    from .core import FinetuneResult, _split_frames

    t0 = time.perf_counter()

    def log(msg: str):
        if verbose:
            print(msg, flush=True)

    if recipe not in CUDA_RECIPES:
        raise InputError(f"unknown recipe {recipe!r}; known: {sorted(CUDA_RECIPES)}")
    rec = CUDA_RECIPES[recipe]
    optimizer = optimizer if optimizer is not None else rec.get("optimizer", "adamw")
    opt_opts = dict(rec.get("optimizer_options", {}))
    opt_opts.update(optimizer_options or {})
    schedule = schedule if schedule is not None else rec.get("schedule", "cosine")
    lr = float(lr) if lr is not None else float(rec.get("lr", 5e-4))
    lr_final = float(lr_final) if lr_final is not None else float(rec.get("lr_final", 5e-5))
    if best_metric not in ("val_f", "val_loss"):
        raise InputError(f"best_metric must be 'val_f' or 'val_loss', got {best_metric!r}")
    swa_epochs = int(swa_epochs)
    if swa_epochs < 0:
        raise InputError(f"swa_epochs must be >= 0, not {swa_epochs}")
    swa_lr_eff = lr * 0.1 if swa_lr is None else float(swa_lr)
    if swa_epochs and swa_lr_eff <= 0.0:
        raise InputError(f"swa_lr must be positive, not {swa_lr_eff}")

    out_p = Path(output)
    out_dir = out_p.parent if out_p.suffix in (".model", ".loup") else out_p
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_out = out_p if out_p.suffix == ".loup" else (out_dir / "finetuned.loup")

    # 1) Ingest & normalize frames
    raw_tr = load_frames_input(train_data)
    raw_va = load_frames_input(valid_data)
    raw_te = load_frames_input(test_data)
    raw_rp = load_frames_input(replay_data)
    if not raw_tr:
        raise InputError("--train data contains no frames")
    if train_weights is not None and len(train_weights) != len(raw_tr):
        raise InputError(f"train_weights has {len(train_weights)} entries for {len(raw_tr)} training frames")
    if replay_weights is not None and len(replay_weights) != len(raw_rp):
        raise InputError(f"replay_weights has {len(replay_weights)} entries for {len(raw_rp)} replay frames")

    def _frame_w(a: Atoms, default: float) -> float:
        if frame_weight_key and frame_weight_key in a.info:
            return float(a.info[frame_weight_key])
        return float(default)

    def _norm(raw: list[Atoms], weights: Sequence[float]) -> list[Atoms]:
        out = []
        for a, w in zip(raw, weights):
            n, ok = normalize_frame(a, energy_key=energy_key, forces_key=forces_key, stress_key=stress_key, weight=w)
            if not ok:
                raise InputError("Training frame missing energy or forces")
            out.append(n)
        return out

    w_tr = [float(x) for x in train_weights] if train_weights is not None else [_frame_w(a, 1.0) for a in raw_tr]
    if replay_weights is not None:
        w_rp = [float(x) for x in replay_weights]
    else:
        w_rp = []
        for a in raw_rp:
            grp = a.info.get(replay_group_key) if replay_group_key else None
            if replay_group_weights is not None and grp in replay_group_weights:
                w_rp.append(float(replay_group_weights[grp]))
            else:
                w_rp.append(_frame_w(a, float(replay_weight)))
    if any((not np.isfinite(w)) or w < 0 for w in w_tr + w_rp):
        raise InputError("frame weights must be finite and >= 0")

    tr_n = _norm(raw_tr, w_tr)
    va_n = _norm(raw_va, [1.0] * len(raw_va))
    te_n = _norm(raw_te, [1.0] * len(raw_te))
    rp_n = _norm(raw_rp, w_rp)
    tr_frames, va_frames, te_frames = _split_frames(tr_n, va_n, te_n, seed=seed)
    tr_all = list(tr_frames) + list(rp_n)
    data_elems = sorted({int(z) for a in (tr_all + va_frames + te_frames) for z in a.numbers})

    # 2) Obtain base .loup bundle (either directly passed .loup or cached/exported via ensure_loup_bundle)
    model_p = Path(str(model))
    active_head = head
    if model_p.is_file() and model_p.suffix == ".loup":
        base_bundle = model_p
    else:
        log(f"[1/5] Resolving base .loup bundle for {model!r} (elements={data_elems})...")
        resolved, _, _ = models.trusted_checkpoint(
            str(model), head=head, checkpoint=checkpoint, sha256=sha256, trusted=trusted, download=download
        )
        if active_head is None and resolved.label is not None:
            active_head = resolved.label.head
        base_bundle = ensure_loup_bundle(
            resolved.path, data_elems, head=active_head,
            charge=None if charge is None else int(charge),
            spin_multiplicity=None if spin_multiplicity is None else int(spin_multiplicity),
        )

    # Resolve strategy ("lora" maps to "top" in pure-CUDA direct weight space)
    eff_strategy = strategy
    if eff_strategy == "lora":
        eff_strategy = "top"
    if eff_strategy == "auto":
        if len(tr_frames) < 12:
            eff_strategy = "readout"
        else:
            # Probe param count / PolarLR
            probe_tr = CudaMaceTrainer(base_bundle, strategy="full", device=device)
            is_big = (probe_tr.n_total > 40_000_000) or (probe_tr.has_lr and probe_tr.n_layers >= 3)
            probe_tr.close()
            eff_strategy = "top" if is_big else "full"

    tr = CudaMaceTrainer(base_bundle, strategy=eff_strategy, device=device)
    e0_shift = None
    try:
        max_atoms = max(len(a) for a in tr_all)
        is_large = (tr.n_total > 40_000_000) or (tr.has_lr and tr.n_layers >= 3)
        if batch_size is not None:
            bs = int(batch_size)
        elif is_large or tr.has_lr or max_atoms >= 150:
            bs = 1
        else:
            bs = max(1, min(4, len(tr_all), 256 // max(1, max_atoms)))
        accum = int(grad_accum) if grad_accum is not None else (4 if (is_large or bs == 1) and len(tr_all) >= 4 else 1)

        bundle_z = _bundle_species(base_bundle) or data_elems
        missing = sorted(set(data_elems) - set(bundle_z))
        if missing or len(bundle_z) != tr.S:
            raise ModelElementError(f"base bundle {base_bundle} has species {bundle_z}; the frames need {data_elems}")
        z_to_sp = {z: i for i, z in enumerate(bundle_z)}
        tr_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in tr_all]
        tr_target_graphs = tr_graphs[: len(tr_frames)]
        rp_graphs = tr_graphs[len(tr_frames) :]
        va_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in va_frames]
        te_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in te_frames]

        n_target_s = sum(1 for g in tr_target_graphs if g["has_S"])
        if stress_weight is None:
            ws = 10.0 if (tr.supports_stress and n_target_s == len(tr_target_graphs) and n_target_s > 0) else 0.0
        else:
            ws = float(stress_weight)
            if ws > 0.0 and tr.has_lr:
                raise InputError("stress_weight > 0 is not supported for long-range (PolarLR) models in the CUDA "
                                 "backend; pass stress_weight=0")
            if ws > 0.0 and not tr.supports_stress:
                raise InputError("stress_weight > 0 needs a libloupmd_ft.so with the stress loss (rebuild)")
            if ws > 0.0 and not any(g["has_S"] for g in tr_graphs):
                log("  stress_weight > 0 but no training frame has a stress label: stress loss off")
                ws = 0.0
        tw = dict(tail_weights or {})
        unknown = set(tw) - {"energy_weight", "force_weight", "stress_weight"}
        if unknown:
            raise InputError(f"tail_weights keys must be energy_weight/force_weight/stress_weight, got {sorted(unknown)}")
        tail_ep = int(math.floor(epochs * tail_start)) if tail_start < 1.0 else int(tail_start)
        tail_ep = max(1, tail_ep)

        tr.set_optimizer(optimizer, **opt_opts)
        oinfo = tr.optimizer_info()
        log(f"[2/5] Pure-CUDA trainer: backend=cuda has_lr={tr.has_lr} layers={tr.n_layers} strategy={eff_strategy} "
            f"trainable={tr.n_trainable:,}/{tr.n_total:,} bs={bs}x{accum} optimizer={optimizer} schedule={schedule} "
            f"recipe={recipe}")
        if optimizer == "soap":
            log(f"  SOAP: {oinfo.get('soap_blocks')} blocks in {oinfo.get('soap_tensors')} tensors (max side "
                f"{oinfo.get('max_block_side')}), Adam on {oinfo.get('adam_tensors')} tensors, state "
                f"{4 * (oinfo.get('workspace_floats', 0) + oinfo.get('extra_state_floats', 0)) / 2**20:.1f} MiB")
        log(f"  frames: train {len(tr_target_graphs)} (stress {n_target_s}), replay {len(rp_graphs)}, valid "
            f"{len(va_graphs)}, test {len(te_graphs)}; weights E {energy_weight} F {force_weight} S {ws} (eV/A^3)")

        eval_bs = max(1, min(4, bs))
        vw = (float(energy_weight), float(force_weight), ws)
        log("[3/5] Zero-shot eval & E0 alignment (pure CUDA)...")
        zero_shot_val = _eval_graphs_cuda(tr, va_graphs, batch_size=eval_bs, use_ema=False, loss_weights=vw)
        zero_shot_test = _eval_graphs_cuda(tr, te_graphs, batch_size=eval_bs, use_ema=False)
        if not keep_e0:
            e0_shift = _fit_e0_cuda(tr, tr_target_graphs, batch_size=eval_bs, use_ema=False, mode=e0_fit,
                                    rel_cut=e0_rel_cut)
            if replay_e0_shift:  # replay references move with the head's E0, as the targets do
                for g in rp_graphs:
                    g["E_ref"] = float(g["E_ref"]) + float(np.sum(e0_shift[g["species"]]))
        after_e0_val = _eval_graphs_cuda(tr, va_graphs, batch_size=eval_bs, use_ema=False, loss_weights=vw)
        log(f"  zero-shot test: F={zero_shot_test['f_mev']:.2f} meV/A E={zero_shot_test['e_mev']:.3f} meV/at | "
            f"after E0 val E={after_e0_val['e_mev']:.3f} meV/at")

        # 4) Pure-CUDA training loop
        rng = np.random.default_rng(seed)
        if eval_every is None:
            eval_every = max(1, min(5, epochs // 5))
        sampler = None
        samp_from = 1
        if frame_sampling:
            so = dict(frame_sampling) if isinstance(frame_sampling, dict) else {}
            samp_from = int(so.pop("from_epoch", 1))
            sampler = _FrameSampler(len(tr_graphs), rng, **so)
        best_val = float("inf")
        best_ep = 0
        best_path = out_dir / ".best_ema.loup"
        history: list[dict] = []
        tr.save(best_path, use_ema=True)

        t_train0 = time.perf_counter()
        steps_per_ep = max(1, math.ceil(len(tr_graphs) / bs))
        per_step_lr = schedule == "loupt"
        total_ep = epochs + swa_epochs
        # SWA: running mean of the trained tensors at the end of each SWA epoch
        swa = _SwaAverage(tr) if swa_epochs else None
        batch_s = 0.0  # wall time of the training batches (backward passes and optimizer steps)
        opt_t0 = tr.optimizer_time()

        swa_note = f" + {swa_epochs} SWA epochs at lr {swa_lr_eff:g}" if swa_epochs else ""
        log(f"[4/5] Pure-CUDA fine-tuning for {epochs} epochs{swa_note}...")
        for ep in range(1, total_ep + 1):
            in_swa = ep > epochs
            # the tail weights apply in the SWA stage when there is one, else after tail_start
            in_tail = in_swa or (swa_epochs == 0 and epochs >= 5 and ep > tail_ep)
            if in_tail and tw:
                we_cur = float(tw.get("energy_weight", energy_weight))
                wf_cur = float(tw.get("force_weight", force_weight))
                ws_cur = float(tw.get("stress_weight", ws)) if ws > 0 else 0.0
            else:
                we_cur = float(energy_weight) * (float(energy_tail_boost) if in_tail else 1.0)
                wf_cur = float(force_weight)
                ws_cur = ws
            if sampler is not None and ep >= samp_from:
                batches, fac = sampler.epoch(bs)
            else:
                perm = rng.permutation(len(tr_graphs))
                batches = [perm[s0 : s0 + bs] for s0 in range(0, len(perm), bs)]
                fac = np.ones(len(batches))
            n_chunks = len(batches)
            t_batches0 = time.perf_counter()
            tr.zero_grad()
            ep_loss = 0.0
            losses = []
            for step_idx, bidx in enumerate(batches):
                pos = (ep - 1) + (step_idx + 1) / n_chunks if per_step_lr else float(ep)
                mult = swa_lr_eff / lr if in_swa else _lr_mult(schedule, epochs, pos, lr, lr_final)
                lr_head = lr * mult
                lr_trunk = (lr if eff_strategy == "top" else lr * float(trunk_lr_mult)) * mult
                b = collate_graphs([tr_graphs[int(i)] for i in bidx])
                f = float(fac[step_idx])
                l = tr.backward_batch(b, we_cur * f, wf_cur * f, 1.0 / float(accum), w_s=ws_cur * f)
                losses.append(l)
                ep_loss += l
                is_step = ((step_idx + 1) % accum == 0) or (step_idx + 1 == n_chunks)
                if is_step:
                    tr.step(lr_head, lr_trunk, max_grad_norm=float(max_grad_norm), anchor_weight=float(anchor_weight),
                            ema_decay_cap=float(ema_decay_cap))
            tr.optimizer_time()  # waits for the last step, so batch_s covers it
            batch_s += time.perf_counter() - t_batches0
            if sampler is not None:
                sampler.update(batches, losses, fac)
            if not np.isfinite(ep_loss):
                raise RuntimeError(f"non-finite training loss in epoch {ep}")

            if in_swa:
                swa.add()

            if (ep % eval_every == 0) or (ep == epochs) or (ep == 1) or (ep == total_ep):
                if in_swa:  # the SWA stage scores the running average
                    old = swa.swap_in()
                    sc = _eval_graphs_cuda(tr, va_graphs, batch_size=eval_bs, use_ema=False, loss_weights=vw)
                    swa.swap_in(old)
                else:
                    sc = _eval_graphs_cuda(tr, va_graphs, batch_size=eval_bs, use_ema=True, loss_weights=vw)
                ep_lr = lr * (swa_lr_eff / lr if in_swa else _lr_mult(schedule, epochs, float(ep), lr, lr_final))
                # "loss" is the validation loss (from sc); "train_loss" the epoch's mean training loss
                history.append({"epoch": ep, "stage": "swa" if in_swa else "main",
                                "train_loss": ep_loss / max(1, n_chunks), "lr": ep_lr,
                                "time_s": round(time.perf_counter() - t_train0, 2), **sc})
                s_txt = (f" dP={sc['p_mean_gpa']:+.3f} GPa S={sc['s_gpa']:.3f} GPa" if sc.get("s_gpa") is not None else "")
                log(f"  [CUDA {'SWA' if in_swa else 'ep'} {ep:3d}/{total_ep}] loss={ep_loss / max(1, n_chunks):.4f} "
                    f"val_F={sc['f_mev']:.2f} meV/A val_E={sc['e_mev']:.3f} meV/at{s_txt} val_loss={sc['loss']:.4f}")
                key = sc["f_mev"] if best_metric == "val_f" else sc["loss"]
                if not in_swa and (key < best_val or not keep_best):
                    best_val = key
                    best_ep = ep
                    tr.save(best_path, use_ema=True)
        final_weights = "best_ema"
        if swa is not None and swa.mean is not None:  # the SWA average is the result (as in the PyTorch backend)
            swa.swap_in()
            tr.save(best_path, use_ema=False)
            final_weights = "swa_average"
        train_s = time.perf_counter() - t_train0
        opt_time = None
        opt_t1 = tr.optimizer_time()
        if opt_t0 is not None and opt_t1 is not None and opt_t1[1] > opt_t0[1]:
            ms, n = opt_t1[0] - opt_t0[0], opt_t1[1] - opt_t0[1]
            opt_time = {"steps": n, "ms_per_step": round(ms / n, 4),
                        "share_of_batches": round(ms / 1e3 / batch_s, 4) if batch_s > 0 else None}
            share = "" if opt_time["share_of_batches"] is None else f", {opt_time['share_of_batches']:.0%} of the " \
                f"training batches' {batch_s:.1f} s"
            log(f"  optimizer ({optimizer}): {opt_time['ms_per_step']:.2f} ms per step over {n} steps{share}")
    finally:
        tr.close()

    # Load best EMA bundle for final E0 polish + test eval + libloupmd.so parity check
    tr_best = CudaMaceTrainer(best_path, strategy="readout", device=device)
    try:
        e0_refit = None
        if not keep_e0:
            e0_refit = _fit_e0_cuda(tr_best, tr_target_graphs, batch_size=eval_bs, use_ema=False, mode=e0_fit,
                                    rel_cut=e0_rel_cut)
        valid_metrics = _eval_graphs_cuda(tr_best, va_graphs, batch_size=eval_bs, use_ema=False, loss_weights=vw)
        test_metrics = _eval_graphs_cuda(tr_best, te_graphs, batch_size=eval_bs, use_ema=False)
        tr_best.save(bundle_out, use_ema=False)
        n_total = tr_best.n_total
        has_lr = tr_best.has_lr
    finally:
        tr_best.close()
    if best_path.exists():
        best_path.unlink()

    # Verify saved .loup loads and matches libloupmd.so inference engine (energy, forces and, where available, stress)
    gate_passed = None
    gate_metrics = None
    if verify:
        tr_v = CudaMaceTrainer(bundle_out, strategy="readout", device=device)
        eng = _core.LoupEngine(bundle_out, device_id=device)
        try:
            probe = te_graphs[: min(3, len(te_graphs))]
            de_l, df_l, ds_l = [], [], []
            for g in probe:
                b1 = collate_graphs([g])
                at = g["atoms"]
                periodic = all(bool(p) for p in at.pbc) and abs(float(np.linalg.det(at.cell.array))) > 1e-9
                want_s = tr_v.supports_stress and periodic
                if want_s:
                    ep, fp, sp = tr_v.eval_batch(b1, use_ema=False, compute_stress=True)
                else:
                    ep, fp = tr_v.eval_batch(b1, use_ema=False)
                eng.set_system(at.numbers, at.get_masses(), skin=0.5)
                en_l, f_l, s_l = eng.evaluate(at.positions, at.cell.array, compute_stress=bool(want_s))
                de_l.append(abs(float(ep[0]) - float(en_l)) / max(1, len(at)) * 1000.0)
                df_l.append(float(np.max(np.abs(fp - f_l))))
                if want_s:
                    ds_l.append(float(np.max(np.abs(sp[0] - np.asarray(s_l, dtype=np.float64).reshape(3, 3)))))
            dE = max(de_l) if de_l else 0.0
            dF = max(df_l) if df_l else 0.0
            dS = max(ds_l) if ds_l else None
            gate_passed = (dE < 0.05) and (dF < 1e-3) and (dS is None or dS < 1e-5)
            gate_metrics = {"dE_mev_at": round(dE, 6), "dF_max_ev_a": round(dF, 7),
                            "dS_max_ev_a3": None if dS is None else float(f"{dS:.3e}"), "engine": "libloupmd.so"}
            log(f"[5/5] Saved {bundle_out} | test F={test_metrics['f_mev']:.2f} meV/A E={test_metrics['e_mev']:.3f} meV/at | "
                f"Engine parity: {'PASS' if gate_passed else 'FAIL'} ({gate_metrics})")
        finally:
            del eng
            tr_v.close()

    wall_s = time.perf_counter() - t0
    report = {
        "backend": "cuda",
        "recipe": recipe,
        "base_model": str(model),
        "base_bundle": str(base_bundle),
        "model_class": "PolarMACE" if has_lr else "ScaleShiftMACE",
        "head": active_head,
        "strategy": eff_strategy,
        "elements": data_elems,
        "n_total_params": n_total,
        "settings": {
            "epochs": epochs, "lr": lr, "lr_final": lr_final, "schedule": schedule, "trunk_lr_mult": trunk_lr_mult,
            "batch_size": bs, "grad_accum": accum, "energy_weight": energy_weight, "force_weight": force_weight,
            "stress_weight": ws, "anchor_weight": anchor_weight, "energy_tail_boost": energy_tail_boost,
            "tail_start_epoch": tail_ep, "tail_weights": tw or None, "best_metric": best_metric,
            "eval_every": eval_every, "max_grad_norm": max_grad_norm, "ema_decay_cap": ema_decay_cap,
            "optimizer": optimizer, "optimizer_options": opt_opts, "optimizer_info": oinfo,
            "frame_sampling": frame_sampling, "e0_fit": e0_fit, "e0_rel_cut": e0_rel_cut,
            "replay_e0_shift": replay_e0_shift, "seed": seed,
            "swa_epochs": swa_epochs, "swa_lr": swa_lr_eff if swa_epochs else None,
            "n_train": len(tr_target_graphs), "n_replay": len(rp_graphs), "n_valid": len(va_graphs),
        },
        "e0_shift_by_species": None if e0_shift is None else dict(zip(map(int, bundle_z), map(float, e0_shift))),
        "e0_refit_by_species": None if e0_refit is None else dict(zip(map(int, bundle_z), map(float, e0_refit))),
        "best_ep": best_ep,
        "final_weights": final_weights,
        "train_time_s": round(train_s, 3),
        "optimizer_time": opt_time,
        "wall_time_s": round(wall_s, 3),
        "zero_shot_val": zero_shot_val,
        "after_e0_val": after_e0_val,
        "zero_shot_test": zero_shot_test,
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "gate_passed": gate_passed,
        "gate_metrics": gate_metrics,
        "history": history,
        "bundle_path": str(bundle_out),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=float) + "\n")
    return FinetuneResult(
        model_path=bundle_out,
        bundle_path=bundle_out,
        report_path=report_path,
        base_model=str(model),
        model_class="PolarMACE" if has_lr else "ScaleShiftMACE",
        head=active_head,
        strategy=eff_strategy,
        elements=tuple(data_elems),
        zero_shot_metrics=zero_shot_test,
        test_metrics=test_metrics,
        gate_passed=gate_passed,
        wall_time_s=round(wall_s, 3),
        report=report,
    )
