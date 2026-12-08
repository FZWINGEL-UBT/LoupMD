"""Pure-CUDA foundation MACE fine-tuning backend (``libloupmd_ft.so``) — zero PyTorch in training or inference."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from loupmd import _core, models
from loupmd.bundles import ensure_loup_bundle
from loupmd.errors import InputError, ModelElementError
from .._lib import find_native_lib
from ..data import _extract_stress, _pad_nonperiodic_for_engine, load_frames_input, normalize_frame


def _find_ft_library() -> Path:
    return find_native_lib(
        "libloupmd_ft.so",
        env_var="LOUP_FT_LIB",
        make_target="mace-ft-lib",
        auto_build=False,
    )


class MaceFtOptConfig(ctypes.Structure):
    """Mirror of ``MaceFtOptConfig`` (src/train/mace_ft/mace_ft_opt_config.h); keep the field order."""

    _fields_ = [
        ("kind", ctypes.c_int),
        ("beta1", ctypes.c_float), ("beta2", ctypes.c_float), ("eps", ctypes.c_float),
        ("weight_decay", ctypes.c_float),
        ("amsgrad", ctypes.c_int), ("cautious", ctypes.c_int),
        ("soap_beta1", ctypes.c_double), ("soap_beta2", ctypes.c_double), ("soap_eps", ctypes.c_double),
        ("muon_lr_mult", ctypes.c_double), ("jacobi_tol", ctypes.c_double),
        ("soap_every", ctypes.c_int), ("soap_f64", ctypes.c_int), ("soap_jacobi", ctypes.c_int),
        ("soap_max_dim", ctypes.c_int), ("jacobi_sweeps", ctypes.c_int),
    ]


_OPT_KINDS = {"adamw": 0, "adam": 1, "soap": 2}

# Which weights to evaluate or save: the live ones, the EMA, or the SWA average.
W_LIVE, W_EMA, W_SWA = 0, 1, 2

_LIB_CACHE = None


_CUSOLVER_NAMES = ("libcusolver.so.12", "libcusolver.so.13")
_CUSOLVER_PIP = "pip install 'cuda-toolkit[cusolver]==13.2.2'"

# Return codes of mace_ft_set_optimizer and mace_ft_soap_block_run besides 0 and -1.
_RC_OPTION, _RC_NO_CUSOLVER = -2, -3


def _optimizer_error(call: str, rc: int, msg: str) -> Exception:
    """The error for a refused optimizer set-up: :class:`InputError` for an option the library cannot run (-2) and for
    a missing cuSOLVER (-3), RuntimeError for anything else."""
    if rc == _RC_NO_CUSOLVER:
        return InputError(
            "soap_eig='eigh' needs cuSOLVER, which could not be loaded", why=msg,
            next_step=f"{_CUSOLVER_PIP}, then restart Python: the library looks for cuSOLVER only once per process. "
                      "Or use soap_eig='jacobi', which needs no cuSOLVER (sides up to 256).")
    if rc == _RC_OPTION:
        return InputError(f"the CUDA backend cannot run these optimizer options: {msg}")
    return RuntimeError(f"{call} failed: {msg}")


def ensure_cusolver() -> str | None:
    """Make cuSOLVER loadable by its name for the SOAP eigh refresh (the library opens it with dlopen, as
    ``loupmd._core.ensure_cufft`` does for cuFFT): from the loader path, else preloaded with RTLD_GLOBAL from the
    nvidia pip wheels (``nvidia/cu13/lib`` of cuda-toolkit 13, or ``nvidia/cusolver/lib``).

    Returns where cuSOLVER will come from: ``LOUP_CUSOLVER_LIB`` when set (the library opens that file and nothing
    else, so nothing is preloaded), the name or file that loaded, or None (the library then refuses eigh with the
    install line)."""
    override = os.environ.get("LOUP_CUSOLVER_LIB")
    if override:
        return override
    candidates = list(_CUSOLVER_NAMES)
    spec = importlib.util.find_spec("nvidia")
    for base in (spec.submodule_search_locations or []) if spec is not None else []:
        for sub in ("cu13/lib", "cusolver/lib"):
            for name in _CUSOLVER_NAMES:
                f = Path(base) / sub / name
                if f.exists():
                    candidates.append(str(f))
    for c in candidates:
        try:
            ctypes.CDLL(c, mode=ctypes.RTLD_GLOBAL)
            return c
        except OSError:
            pass
    return None


def _load_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(_find_ft_library()))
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
    lib.mace_ft_eval_batch_s.argtypes = [
        c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_i, c_dp, c_fp, c_dp
    ]
    lib.mace_ft_eval_batch_s.restype = c_i
    lib.mace_ft_zero_grad.argtypes = [c_p]
    lib.mace_ft_zero_grad.restype = c_i
    lib.mace_ft_backward_batch.argtypes = [
        c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_dp, c_fp, c_f, c_f, c_f, c_dp
    ]
    lib.mace_ft_backward_batch.restype = c_i
    lib.mace_ft_backward_batch_s.argtypes = [
        c_p, c_i, c_i, c_i, c_ip, c_ip, c_ip, c_fp, c_ip, c_ip, c_fp, c_dp, c_dp, c_dp, c_fp, c_dp,
        c_f, c_f, c_f, c_f, c_dp
    ]
    lib.mace_ft_backward_batch_s.restype = c_i
    lib.mace_ft_step.argtypes = [c_p, c_f, c_f, c_f, c_f, c_f]
    lib.mace_ft_step.restype = c_i
    lib.mace_ft_save.argtypes = [c_p, c_cp, c_i]
    lib.mace_ft_save.restype = c_i
    lib.mace_ft_swa_update.argtypes = [c_p]
    lib.mace_ft_swa_update.restype = c_i
    lib.mace_ft_swa_count.argtypes = [c_p]
    lib.mace_ft_swa_count.restype = c_i
    lib.mace_ft_save_sel.argtypes = [c_p, c_cp, c_i]
    lib.mace_ft_save_sel.restype = c_i
    lib.mace_ft_param_get.argtypes = [c_p, c_i, c_i, c_fp]
    lib.mace_ft_param_get.restype = c_i
    lib.mace_ft_param_set.argtypes = [c_p, c_i, c_i, c_fp]
    lib.mace_ft_param_set.restype = c_i
    lib.mace_ft_param_meta.argtypes = [c_p, c_i, c_cp, c_i, c_i64p, c_ip]
    lib.mace_ft_param_meta.restype = c_i
    lib.mace_ft_param_get_elem.argtypes = [c_p, c_i, c_i64, c_fp, c_fp]
    lib.mace_ft_param_get_elem.restype = c_i
    lib.mace_ft_param_set_elem.argtypes = [c_p, c_i, c_i64, c_f]
    lib.mace_ft_param_set_elem.restype = c_i
    lib.mace_ft_set_optimizer.argtypes = [c_p, ctypes.POINTER(MaceFtOptConfig)]
    lib.mace_ft_set_optimizer.restype = c_i
    lib.mace_ft_soap_block_run.argtypes = [
        c_i, c_i, c_i, c_i, c_fp, c_fp, ctypes.POINTER(MaceFtOptConfig), c_d, c_fp, c_dp, c_dp, c_cp, c_i
    ]
    lib.mace_ft_soap_block_run.restype = c_i
    lib.mace_ft_soap_plan_size.argtypes = [c_p]
    lib.mace_ft_soap_plan_size.restype = c_i
    lib.mace_ft_soap_plan.argtypes = [c_p, c_i, c_i64p]
    lib.mace_ft_soap_plan.restype = c_i
    lib.mace_ft_soap_stats.argtypes = [c_p, c_dp]
    lib.mace_ft_soap_stats.restype = c_i
    lib.mace_ft_last_error.argtypes = [c_p]
    lib.mace_ft_last_error.restype = c_cp

    _LIB_CACHE = lib
    return lib


def build_frame_graph(atoms: Atoms, z_to_sp: dict[int, int], r_max: float) -> dict:
    """Pre-compute directed edge list (vec = pos[rcv] - pos[snd] + shift) matching libloupmd.so.

    ``S_ref`` / ``has_stress`` come from the original frame: a stress needs a periodic cell and a readable ``REF_stress``.
    ``periodic`` is False for a frame that was padded into a box for the engine.
    """
    s_ref = _extract_stress(atoms, atoms.info.get("REF_stress")) if all(atoms.pbc) else None
    has_stress = s_ref is not None  # Voigt-6, 3x3 or 9 values; anything else counts as no stress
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
    return {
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
        "S_ref": s_ref,
        "has_stress": has_stress,
        "periodic": not padded,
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
    S_ref = np.zeros((G, 3, 3), dtype=np.float64)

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
        if g["has_stress"]:
            S_ref[gi] = g["S_ref"]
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
        "has_stress": all(g["has_stress"] for g in graphs),
    }


def _ptr_i(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _ptr_f(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_d(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def soap_block_run(w0: np.ndarray, grads: np.ndarray, cfg: dict,
                   lr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs ``len(grads)`` steps of the library's SOAP block engine on one block stack, for tests.

    ``w0`` [b, m, n] and ``grads`` [steps, b, m, n] are float32; ``cfg`` comes from
    ``loupgym.finetune.optim.cuda_optimizer_config``. No clipping and no EMA. Returns the final weights and the last
    bases Q_L [b, m, m] and Q_R [b, n, n] (float64)."""
    w0 = np.ascontiguousarray(w0, dtype=np.float32)
    grads = np.ascontiguousarray(grads, dtype=np.float32)
    if w0.ndim != 3 or grads.ndim != 4 or grads.shape[1:] != w0.shape:
        raise ValueError(f"soap_block_run: w0 must be [b, m, n] and grads [steps, b, m, n], got {w0.shape} and "
                         f"{grads.shape}")
    b, m, n = w0.shape
    w = np.empty_like(w0)
    QL = np.empty((b, m, m), dtype=np.float64)
    QR = np.empty((b, n, n), dtype=np.float64)
    if not cfg.get("soap_jacobi"):
        ensure_cusolver()
    c = MaceFtOptConfig(**{**cfg, "kind": _OPT_KINDS[cfg["kind"]]})
    err = ctypes.create_string_buffer(1024)
    rc = _load_lib().mace_ft_soap_block_run(b, m, n, grads.shape[0], _ptr_f(w0), _ptr_f(grads), ctypes.byref(c),
                                            float(lr), _ptr_f(w), _ptr_d(QL), _ptr_d(QR), err, len(err))
    if rc != 0:
        raise _optimizer_error("mace_ft_soap_block_run", rc, err.value.decode())
    return w, QL, QR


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

    def eval_batch(self, batch: dict, use_ema: bool = False) -> tuple[np.ndarray, np.ndarray]:
        E_out, F_out, _ = self.eval_batch_s(batch, weights=W_EMA if use_ema else W_LIVE)
        return E_out, F_out

    def eval_batch_s(
        self, batch: dict, weights: int = W_LIVE, stress: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Energies ``[G]`` (eV), forces ``[N, 3]`` (eV/A) and, with ``stress``, stresses ``[9G]`` (3x3 row-major, eV/A^3).

        ``weights``: ``W_LIVE``, ``W_EMA`` or ``W_SWA`` (the SWA average).
        """
        E_out = np.zeros(batch["G"], dtype=np.float64)
        F_out = np.zeros(batch["N"] * 3, dtype=np.float32)
        S_out = np.zeros(9 * batch["G"], dtype=np.float64) if stress else None
        rc = self._lib.mace_ft_eval_batch_s(
            self._h, batch["G"], batch["N"], batch["E"],
            _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
            _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
            _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
            int(weights), _ptr_d(E_out), _ptr_f(F_out), _ptr_d(S_out) if stress else None,
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_eval_batch_s failed: {self._err()}")
        return E_out, F_out.reshape(batch["N"], 3), S_out

    def zero_grad(self) -> None:
        if self._lib.mace_ft_zero_grad(self._h) != 0:
            raise RuntimeError(self._err())

    def backward_batch(self, batch: dict, w_e: float, w_f: float, inv_accum: float = 1.0, w_s: float = 0.0) -> float:
        """Accumulates the gradients of the weighted loss of ``batch`` and returns the loss.

        The stress term (weight ``w_s``) is used only when ``w_s > 0`` and every frame of the batch has a stress.
        """
        loss = ctypes.c_double()
        with_stress = w_s > 0.0 and bool(batch["has_stress"])
        rc = self._lib.mace_ft_backward_batch_s(
            self._h, batch["G"], batch["N"], batch["E"],
            _ptr_i(batch["species"]), _ptr_i(batch["atom_graph"]), _ptr_i(batch["graph_natoms"]),
            _ptr_f(batch["graph_w"]), _ptr_i(batch["senders"]), _ptr_i(batch["receivers"]),
            _ptr_f(batch["vec_len"]), _ptr_d(batch["pos64"]), _ptr_d(batch["cells"]),
            _ptr_d(batch["E_ref"]), _ptr_f(batch["F_ref"]), _ptr_d(batch["S_ref"]) if with_stress else None,
            float(w_e), float(w_f), float(w_s) if with_stress else 0.0, float(inv_accum), ctypes.byref(loss),
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_backward_batch_s failed: {self._err()}")
        return float(loss.value)

    def set_optimizer(self, cfg: dict) -> None:
        """Sets the optimizer from ``loupgym.finetune.optim.cuda_optimizer_config``; call before the first step.

        Raises :class:`InputError` for options the library refuses (``soap_eig="jacobi"`` with a side above 256 not cut
        by ``soap_max_dim``, for example) and when ``eigh`` finds no cuSOLVER."""
        if cfg["kind"] == "soap" and not cfg.get("soap_jacobi"):
            ensure_cusolver()
        c = MaceFtOptConfig(**{**cfg, "kind": _OPT_KINDS[cfg["kind"]]})
        rc = self._lib.mace_ft_set_optimizer(self._h, ctypes.byref(c))
        if rc != 0:
            raise _optimizer_error("mace_ft_set_optimizer", rc, self._err())

    def soap_plan(self) -> list[tuple[int, int, int, int, int, int, int, int]]:
        """The soap optimizer's SOAP block stacks (empty for adamw / adam): per stack (tensor index, b, m, n, offset,
        batch stride, row stride, column stride), in elements of the flat tensor, so that
        ``torch.as_strided(t, (b, m, n), (sb, sm, sn), offset)`` is the stack. Tensors not listed train with Adam."""
        n = self._lib.mace_ft_soap_plan_size(self._h)
        if n < 0:
            raise RuntimeError(f"mace_ft_soap_plan_size failed: {self._err()}")
        out, buf = [], (ctypes.c_int64 * 8)()
        for k in range(n):
            if self._lib.mace_ft_soap_plan(self._h, k, buf) != 0:
                raise RuntimeError(f"mace_ft_soap_plan failed: {self._err()}")
            out.append(tuple(int(x) for x in buf))
        return out

    def soap_stats(self) -> dict:
        """The soap optimizer's ``state_bytes`` (device memory it allocated), ``unpreconditioned_sides`` (cut by
        ``soap_max_dim``), ``last_refresh_ms`` (the last basis refresh), ``refreshes`` (so far) and ``opt_ms`` (the GPU
        time of all optimizer steps so far, refreshes included)."""
        buf = (ctypes.c_double * 5)()
        if self._lib.mace_ft_soap_stats(self._h, buf) != 0:
            raise RuntimeError(f"mace_ft_soap_stats failed: {self._err()}")
        return {"state_bytes": int(buf[0]), "unpreconditioned_sides": int(buf[1]), "last_refresh_ms": float(buf[2]),
                "refreshes": int(buf[3]), "opt_ms": float(buf[4])}

    def step(self, lr_head: float, lr_trunk: float, max_grad_norm: float = 10.0,
             anchor_weight: float = 1e-2, ema_decay_cap: float = 0.985) -> None:
        rc = self._lib.mace_ft_step(
            self._h, float(lr_head), float(lr_trunk), float(max_grad_norm), float(anchor_weight), float(ema_decay_cap)
        )
        if rc != 0:
            raise RuntimeError(f"mace_ft_step failed: {self._err()}")

    def swa_update(self) -> None:
        """Adds the live weights of the trainable tensors to the SWA running average."""
        if self._lib.mace_ft_swa_update(self._h) != 0:
            raise RuntimeError(f"mace_ft_swa_update failed: {self._err()}")

    def save(self, out_path: str | Path, use_ema: bool = True, weights: int | None = None) -> None:
        """Writes the bundle. ``weights`` (``W_LIVE``, ``W_EMA``, ``W_SWA``) takes precedence over ``use_ema``."""
        sel = (W_EMA if use_ema else W_LIVE) if weights is None else int(weights)
        rc = self._lib.mace_ft_save_sel(self._h, str(out_path).encode(), sel)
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

    def _numel(self, idx: int) -> int:
        num = ctypes.c_int64()
        if self._lib.mace_ft_param_meta(self._h, int(idx), None, 0, ctypes.byref(num), None) != 0:
            raise IndexError(f"no parameter tensor {idx}")
        return int(num.value)

    def get_param(self, idx: int, which: int) -> np.ndarray:
        """A whole tensor as flat float32: ``which`` 0 value, 1 gradient, 2 EMA, 3 SWA average, 4 anchor."""
        out = np.empty(self._numel(idx), dtype=np.float32)
        if self._lib.mace_ft_param_get(self._h, int(idx), int(which), _ptr_f(out)) != 0:
            raise RuntimeError(f"mace_ft_param_get failed: {self._err()}")
        return out

    def set_param(self, idx: int, which: int, arr: np.ndarray) -> None:
        """Overwrites a whole tensor: ``which`` 0 value or 1 gradient."""
        n = self._numel(idx)
        a = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        if a.size != n:
            raise ValueError(f"tensor {idx} has {n} elements, got {a.size}")
        if self._lib.mace_ft_param_set(self._h, int(idx), int(which), _ptr_f(a)) != 0:
            raise RuntimeError(f"mace_ft_param_set failed: {self._err()}")

    def get_param_elem(self, idx: int, elem: int) -> tuple[float, float]:
        v, g = ctypes.c_float(), ctypes.c_float()
        if self._lib.mace_ft_param_get_elem(self._h, idx, int(elem), ctypes.byref(v), ctypes.byref(g)) != 0:
            raise RuntimeError(self._err())
        return float(v.value), float(g.value)

    def set_param_elem(self, idx: int, elem: int, val: float) -> None:
        if self._lib.mace_ft_param_set_elem(self._h, idx, int(elem), float(val)) != 0:
            raise RuntimeError(self._err())


_EV_A3_TO_GPA = 160.2176634


def _stress_weight(stress_weight: float | None, has_dataset_stress: bool, has_lr: bool) -> float:
    """The stress loss weight of a run, by the PyTorch backend's rule. ``None`` (auto) gives 10 when every training
    frame has a stress and the model has no long-range part, else 0. An explicit weight applies only when every training
    frame has a stress. The library has no stress for long-range (POLAR-1) models, so a weight > 0 is refused there."""
    if stress_weight is None:
        return 10.0 if (has_dataset_stress and not has_lr) else 0.0
    w = float(stress_weight)
    if not (w >= 0.0 and math.isfinite(w)):
        raise InputError(f"stress_weight must be >= 0, not {stress_weight}")
    if has_lr and w > 0.0:
        raise InputError("stress_weight > 0 with a long-range (POLAR-1) model: the CUDA backend has no stress for "
                         "long-range models; pass stress_weight=0 or leave it unset")
    return w if has_dataset_stress else 0.0


def _eval_graphs_cuda(tr: CudaMaceTrainer, graphs: Sequence[dict], batch_size: int = 4, use_ema: bool = False,
                      weights: int | None = None) -> dict:
    """Force (meV/A) and energy (meV/atom) RMSEs, and the stress RMSE (GPa) over the sub-batches whose frames all have
    a stress (None when there is none, and for long-range models). ``weights`` takes precedence over ``use_ema``."""
    if not graphs:
        return {"f_mev": 0.0, "e_mev": 0.0, "s_gpa": None}
    sel = (W_EMA if use_ema else W_LIVE) if weights is None else int(weights)
    f_sq, e_mev, s_gpa_sq = [], [], []
    for s0 in range(0, len(graphs), batch_size):
        sub = graphs[s0 : s0 + batch_size]
        b = collate_graphs(sub)
        can_stress = bool(b["has_stress"]) and not tr.has_lr
        ep, fp, sp = tr.eval_batch_s(b, weights=sel, stress=can_stress)
        off = 0
        for g_i, g in enumerate(sub):
            n = g["N"]
            df = fp[off : off + n] - g["F_ref"]
            f_sq.append((df.astype(np.float64) ** 2).ravel())
            e_mev.append(((float(ep[g_i]) - g["E_ref"]) / max(1, n)) * 1000.0)
            if can_stress:
                ds = sp[9 * g_i : 9 * g_i + 9] - np.asarray(g["S_ref"], dtype=np.float64).ravel()
                s_gpa_sq.append((ds * _EV_A3_TO_GPA) ** 2)
            off += n
    return {
        "f_mev": float(np.sqrt(np.mean(np.concatenate(f_sq))) * 1000.0),
        "e_mev": float(np.sqrt(np.mean(np.square(e_mev)))),
        "s_gpa": float(np.sqrt(np.mean(np.concatenate(s_gpa_sq)))) if s_gpa_sq else None,
    }


def _fit_e0_cuda(tr: CudaMaceTrainer, graphs: Sequence[dict], batch_size: int = 4, use_ema: bool = False) -> None:
    if not graphs:
        return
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
    de0, *_ = np.linalg.lstsq(A, y, rcond=None)
    tr.set_e0(tr.get_e0() + de0)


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
    lr: float = 5e-4,
    optimizer: dict | None = None,
    optimizer_block: dict | None = None,
    swa_epochs: int = 0,
    swa_lr: float | None = None,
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
):
    """100% pure-CUDA foundation MACE fine-tuning (zero PyTorch in the training loop).

    ``optimizer`` is the output of :func:`loupgym.finetune.optim.cuda_optimizer_config` (adamw, adam or soap); None
    keeps the trainer's AdamW. ``optimizer_block`` is the block it was made from (:func:`.optim.optimizer_config`),
    which ``report.json`` gives as ``optimizer``, as the PyTorch backend does (``optimizer_cuda`` is the library's
    config); without it the report names only the kind. ``swa_epochs`` > 0 adds the SWA stage of
    :func:`loupgym.finetune.core.finetune` (constant ``swa_lr``, default ``lr / 10``; energy weight x20; the average of
    the weights at the end of every SWA epoch is the result). ``stress_weight`` None is 10 when every training frame
    has a stress and the model has no long-range part, else 0; a batch with a frame without stress has no stress term.
    """
    from .core import FinetuneResult, _split_frames

    swa_epochs = int(swa_epochs)
    if swa_epochs < 0:
        raise InputError(f"swa_epochs must be >= 0, not {swa_epochs}")
    swa_lr_eff = float(lr) * 0.1 if swa_lr is None else float(swa_lr)
    if swa_epochs and swa_lr_eff <= 0.0:
        raise InputError(f"swa_lr must be positive, not {swa_lr_eff}")
    if optimizer_block is None:  # a direct call with the library's config only
        if optimizer is None:
            optimizer_block = {"kind": "adamw"}
        elif optimizer["kind"] == "soap":
            optimizer_block = {"kind": "muon", "matrix": "soap"}
        else:
            optimizer_block = {"kind": optimizer["kind"]}
    t0 = time.perf_counter()

    def log(msg: str):
        if verbose:
            print(msg, flush=True)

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

    def _norm(raw: list[Atoms], w: float) -> list[Atoms]:
        out = []
        for a in raw:
            n, ok = normalize_frame(a, energy_key=energy_key, forces_key=forces_key, stress_key=stress_key, weight=w)
            if not ok:
                raise InputError("Training frame missing energy or forces")
            out.append(n)
        return out

    tr_n = _norm(raw_tr, 1.0)
    va_n = _norm(raw_va, 1.0)
    te_n = _norm(raw_te, 1.0)
    rp_n = _norm(raw_rp, float(replay_weight))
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
    try:
        opt_kind = "adamw" if optimizer is None else optimizer["kind"]
        if optimizer is not None:  # the library takes it only before the first step; None keeps its AdamW as it was
            tr.set_optimizer(optimizer)
        max_atoms = max(len(a) for a in tr_all)
        is_large = (tr.n_total > 40_000_000) or (tr.has_lr and tr.n_layers >= 3)
        if batch_size is not None:
            bs = int(batch_size)
        elif is_large or tr.has_lr or max_atoms >= 150:
            bs = 1
        else:
            bs = max(1, min(4, len(tr_all), 256 // max(1, max_atoms)))
        accum = int(grad_accum) if grad_accum is not None else (4 if (is_large or bs == 1) and len(tr_all) >= 4 else 1)

        log(f"[2/5] Pure-CUDA trainer: backend=cuda has_lr={tr.has_lr} layers={tr.n_layers} strategy={eff_strategy} "
            f"trainable={tr.n_trainable:,}/{tr.n_total:,} bs={bs}x{accum}")

        z_to_sp = {z: i for i, z in enumerate(data_elems)}
        tr_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in tr_all]
        tr_target_graphs = tr_graphs[: len(tr_frames)]
        va_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in va_frames]
        te_graphs = [build_frame_graph(a, z_to_sp, tr.r_max) for a in te_frames]
        ws_eff = _stress_weight(stress_weight, all(g["has_stress"] for g in tr_graphs), bool(tr.has_lr))
        if stress_weight is not None and float(stress_weight) > 0.0 and ws_eff == 0.0:
            log(f"  stress_weight {stress_weight:g} not used: not every training frame has a stress")

        log("[3/5] Zero-shot eval & E0 alignment (pure CUDA)...")
        zero_shot_val = _eval_graphs_cuda(tr, va_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        zero_shot_test = _eval_graphs_cuda(tr, te_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        if not keep_e0:
            _fit_e0_cuda(tr, tr_target_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        after_e0_val = _eval_graphs_cuda(tr, va_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        log(f"  zero-shot test: F={zero_shot_test['f_mev']:.2f} meV/A E={zero_shot_test['e_mev']:.3f} meV/at | "
            f"after E0 val E={after_e0_val['e_mev']:.3f} meV/at")

        # 4) Pure-CUDA training loop
        rng = np.random.default_rng(seed)
        eval_every = max(1, min(5, epochs // 5))
        warmup_ep = max(1, min(5, epochs // 8))
        tail_ep = max(1, int(math.floor(epochs * 0.80)))
        total_ep = epochs + swa_epochs
        best_f = float("inf")
        best_ep = 0
        best_path = out_dir / ".best_ema.loup"
        history: list[dict] = []
        tr.save(best_path, use_ema=True)

        t_train0 = time.perf_counter()
        batches_s = 0.0  # wall time of the training batches (backward and optimizer steps), without the evaluations
        swa_note = f" + {swa_epochs} SWA epochs at lr {swa_lr_eff:g}" if swa_epochs else ""
        log(f"[4/5] Pure-CUDA fine-tuning for {epochs} epochs{swa_note} (optimizer {opt_kind}, ws={ws_eff:g})...")
        for ep in range(1, total_ep + 1):
            in_swa = ep > epochs
            if in_swa:  # constant SWA lr; head and trunk keep their ratio
                lr_mult = swa_lr_eff / float(lr)
            elif ep <= warmup_ep:
                lr_mult = 0.2 + 0.8 * (ep / warmup_ep)
            else:
                frac = min(1.0, (ep - warmup_ep) / max(1, epochs - warmup_ep))
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
            lr_head = float(lr) * lr_mult
            lr_trunk = (float(lr) if eff_strategy == "top" else float(lr) * float(trunk_lr_mult)) * lr_mult
            boost = in_swa or (swa_epochs == 0 and epochs >= 5 and ep > tail_ep)
            we_cur = float(energy_weight) * (20.0 if boost else 1.0)
            wf_cur = float(force_weight)

            perm = rng.permutation(len(tr_graphs))
            n_chunks = max(1, math.ceil(len(perm) / bs))
            tr.zero_grad()
            ep_loss = 0.0
            n_batches = 0
            t_batches0 = time.perf_counter()
            for step_idx, s0 in enumerate(range(0, len(perm), bs)):
                sub = [tr_graphs[int(i)] for i in perm[s0 : s0 + bs]]
                b = collate_graphs(sub)
                ws_b = ws_eff if b["has_stress"] else 0.0  # no stress term for a batch with a frame without stress
                ep_loss += tr.backward_batch(b, we_cur, wf_cur, 1.0 / float(accum), w_s=ws_b)
                n_batches += 1
                is_step = ((step_idx + 1) % accum == 0) or (step_idx + 1 == n_chunks)
                if is_step:
                    tr.step(lr_head, lr_trunk, max_grad_norm=10.0, anchor_weight=float(anchor_weight), ema_decay_cap=0.985)
            batches_s += time.perf_counter() - t_batches0
            if in_swa:
                tr.swa_update()

            if (ep % eval_every == 0) or ep in (1, epochs, total_ep):
                # the SWA stage scores the running average, the main stage the EMA
                sc = _eval_graphs_cuda(tr, va_graphs, batch_size=max(1, min(4, bs)), weights=W_SWA if in_swa else W_EMA)
                history.append({"epoch": ep, "stage": "swa" if in_swa else "main",
                                "loss": ep_loss / max(1, n_batches), **sc})
                s_note = f" val_S={sc['s_gpa']:.4f} GPa" if sc["s_gpa"] is not None else ""
                log(f"  [CUDA {'SWA ' if in_swa else ''}ep {ep:3d}/{total_ep}] loss={ep_loss / max(1, n_batches):.4f} "
                    f"val_F={sc['f_mev']:.2f} meV/A val_E={sc['e_mev']:.3f} meV/at{s_note}")
                if not in_swa and sc["f_mev"] < best_f:
                    best_f = sc["f_mev"]
                    best_ep = ep
                    tr.save(best_path, use_ema=True)
        train_s = time.perf_counter() - t_train0
        final_weights = "swa_average" if swa_epochs > 0 else "best_ema"
        final_path = best_path
        if swa_epochs > 0:
            final_path = out_dir / ".swa_average.loup"
            tr.save(final_path, weights=W_SWA)
        soap_stats = tr.soap_stats() if opt_kind == "soap" else None
        if soap_stats is not None:
            opt_s = soap_stats["opt_ms"] / 1e3
            log(f"  SOAP: {soap_stats['refreshes']} basis refreshes (last {soap_stats['last_refresh_ms']:.1f} ms), "
                f"state {soap_stats['state_bytes'] / 1e6:.1f} MB, "
                f"{soap_stats['unpreconditioned_sides']} sides unpreconditioned; optimizer steps {opt_s:.2f} s of "
                f"{batches_s:.2f} s in the training batches ({100.0 * opt_s / max(batches_s, 1e-9):.0f} %)")
    finally:
        tr.close()

    # Load the final weights (SWA average or best EMA) for the E0 polish + test eval + libloupmd.so parity check
    tr_best = CudaMaceTrainer(final_path, strategy="readout", device=device)
    try:
        if not keep_e0:
            _fit_e0_cuda(tr_best, tr_target_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        test_metrics = _eval_graphs_cuda(tr_best, te_graphs, batch_size=max(1, min(4, bs)), use_ema=False)
        tr_best.save(bundle_out, use_ema=False)
        n_total = tr_best.n_total
        has_lr = tr_best.has_lr
        r_max_val = tr_best.r_max
    finally:
        tr_best.close()
    for tmp in {best_path, final_path}:
        if tmp.exists():
            tmp.unlink()

    # Verify saved .loup loads and matches libloupmd.so inference engine!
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
                with_s = g["periodic"] and not tr_v.has_lr  # the stress of periodic frames too (eV/A^3)
                ep, fp, sp = tr_v.eval_batch_s(b1, weights=W_LIVE, stress=with_s)
                at = g["atoms"]
                eng.set_system(at.numbers, at.get_masses(), skin=0.5)
                en_l, f_l, s_l = eng.evaluate(at.positions, at.cell.array, compute_stress=with_s)
                de_l.append(abs(float(ep[0]) - float(en_l)) / max(1, len(at)) * 1000.0)
                df_l.append(float(np.max(np.abs(fp - f_l))))
                if with_s:
                    ds_l.append(float(np.max(np.abs(sp - np.asarray(s_l, dtype=np.float64).reshape(-1)))))
            dE = max(de_l) if de_l else 0.0
            dF = max(df_l) if df_l else 0.0
            dS = max(ds_l) if ds_l else 0.0
            gate_passed = (dE < 0.05) and (dF < 1e-3) and (not ds_l or dS < 1e-5)
            gate_metrics = {"dE_mev_at": round(dE, 6), "dF_max_ev_a": round(dF, 7),
                            "dS_max_ev_a3": round(dS, 8) if ds_l else None, "engine": "libloupmd.so"}
            log(f"[5/5] Saved {bundle_out} | test F={test_metrics['f_mev']:.2f} meV/A E={test_metrics['e_mev']:.3f} meV/at | "
                f"Engine parity: {'PASS' if gate_passed else 'FAIL'} ({gate_metrics})")
        finally:
            del eng
            tr_v.close()

    wall_s = time.perf_counter() - t0
    report = {
        "backend": "cuda",
        "base_model": str(model),
        "base_bundle": str(base_bundle),
        "model_class": "PolarMACE" if has_lr else "ScaleShiftMACE",
        "head": active_head,
        "strategy": eff_strategy,
        "elements": data_elems,
        "n_total_params": n_total,
        "optimizer": dict(optimizer_block),
        "optimizer_cuda": dict(optimizer) if optimizer is not None else None,
        "epochs": epochs,
        "swa_epochs": swa_epochs,
        "swa_lr": swa_lr_eff if swa_epochs else None,
        "final_weights": final_weights,
        "stress_weight": ws_eff,
        "soap_stats": soap_stats,
        "best_ep": best_ep,
        "train_time_s": round(train_s, 3),
        "wall_time_s": round(wall_s, 3),
        "zero_shot_val": zero_shot_val,
        "zero_shot_test": zero_shot_test,
        "test_metrics": test_metrics,
        "gate_passed": gate_passed,
        "gate_metrics": gate_metrics,
        "history": history,
        "bundle_path": str(bundle_out),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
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
