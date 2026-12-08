"""End-to-end runs of the CUDA fine-tune backend (``loupgym.finetune(..., backend="cuda")``), and its default AdamW
path against the library it started from."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from ase.io import write
from ase.stress import full_3x3_to_voigt_6_stress

import loupgym
from loupgym.finetune.cuda_backend import _find_ft_library
from loupmd import LoupEngine

from gpu_support import srtio3


def _write_frames(path, bundle, n: int, seed: int = 0, stress: bool = True):
    """``n`` rattled, slightly strained 2x2x2 SrTiO3 frames labelled with the base model (``bundle``) plus noise:
    energy, forces and (``stress``) stress (Voigt), written to ``path / "train.xyz"``."""
    rng = np.random.default_rng(seed)
    eng = LoupEngine(bundle, device_id=0)
    frames = []
    for k in range(n):
        at = srtio3(2)
        strain = np.eye(3) + rng.normal(0.0, 0.01, (3, 3))
        at.set_cell(at.cell.array @ (0.5 * (strain + strain.T)), scale_atoms=True)
        at.rattle(stdev=0.05, seed=seed + k)
        eng.set_system(at.numbers, at.get_masses(), skin=0.5)
        e, f, s = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
        at.info["REF_energy"] = float(e) + rng.normal(0.0, 0.02)
        at.arrays["REF_forces"] = np.asarray(f, dtype=np.float64) + rng.normal(0.0, 0.02, (len(at), 3))
        noise = rng.normal(0.0, 2e-4, (3, 3))
        if stress:
            at.info["REF_stress"] = full_3x3_to_voigt_6_stress(np.asarray(s).reshape(3, 3) + 0.5 * (noise + noise.T))
        frames.append(at)
    out = path / "train.xyz"
    write(out, frames, format="extxyz")
    return out


def test_cuda_finetune_soap_swa_stress_smoke(model_path, sto_bundle, tmp_path):
    """soap on every trainable tensor (strategy full: the trunk's matrices too), the SWA stage and the stress loss."""
    r = loupgym.finetune(model=model_path, trusted=True, train_data=_write_frames(tmp_path, sto_bundle, 12),
                         backend="cuda", strategy="full", optimizer="soap", swa_epochs=2, epochs=2, lr=1e-4,
                         output=tmp_path / "out")
    rep = r.report
    assert rep["strategy"] == "full" and rep["final_weights"] == "swa_average" and rep["stress_weight"] == 10.0
    assert rep["test_metrics"]["s_gpa"] is not None and rep["gate_passed"]
    assert rep["gate_metrics"]["dS_max_ev_a3"] is not None
    assert [h["stage"] for h in rep["history"]][-1] == "swa" and rep["soap_stats"]["refreshes"] >= 1
    assert rep["soap_stats"]["opt_ms"] > 0.0
    assert rep["swa_epochs"] == 2 and rep["swa_lr"] == pytest.approx(1e-5)
    # the user's block, as on the PyTorch backend; the library's config beside it
    assert rep["optimizer"] == {"kind": "muon", "matrix": "soap"} and rep["optimizer_cuda"]["kind"] == "soap"


def test_cuda_finetune_default_adamw_without_stress(model_path, sto_bundle, tmp_path):
    """The default branch of finetune_cuda: no optimizer options, no SWA, frames without a stress."""
    r = loupgym.finetune(model=model_path, trusted=True, epochs=2, backend="cuda", output=tmp_path / "out",
                         train_data=_write_frames(tmp_path, sto_bundle, 12, stress=False))
    rep = r.report
    assert rep["final_weights"] == "best_ema" and rep["stress_weight"] == 0.0 and rep["gate_passed"]
    assert rep["history"][-1]["stage"] == "main" and rep["swa_epochs"] == 0 and rep["swa_lr"] is None
    assert rep["optimizer"] == {"kind": "adamw"} and rep["optimizer_cuda"] is None and rep["soap_stats"] is None
    assert rep["test_metrics"]["s_gpa"] is None


# A short default AdamW run through the old C ABI only (c30dc15: create, backward_batch, step, param_get_elem and
# their helpers), bound by hand: the base library has none of the newer symbols that cuda_backend._load_lib binds.
# argv: library, bundle, frames (extxyz), output folder, steps, seed, sample size.
_SHORT_ADAMW_CHILD = r"""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from loupgym.finetune.cuda_backend import build_frame_graph, collate_graphs

lib_path, bundle, xyz, out = sys.argv[1:5]
steps, seed, n_sample = (int(x) for x in sys.argv[5:8])
c_i, c_i64, c_f, c_d, c_p, c_cp = (ctypes.c_int, ctypes.c_int64, ctypes.c_float, ctypes.c_double, ctypes.c_void_p,
                                   ctypes.c_char_p)
ip, i64p, fp, dp = (ctypes.POINTER(t) for t in (c_i, c_i64, c_f, c_d))
lib = ctypes.CDLL(lib_path)
for name, args, res in (
    ("mace_ft_create", [c_cp, c_cp, c_i, c_cp, c_i], c_p),
    ("mace_ft_destroy", [c_p], None),
    ("mace_ft_info", [c_p, ip, ip, ip, ip, i64p, i64p, dp], c_i),
    ("mace_ft_zero_grad", [c_p], c_i),
    ("mace_ft_backward_batch", [c_p, c_i, c_i, c_i, ip, ip, ip, fp, ip, ip, fp, dp, dp, dp, fp, c_f, c_f, c_f, dp],
     c_i),
    ("mace_ft_step", [c_p, c_f, c_f, c_f, c_f, c_f], c_i),
    ("mace_ft_param_meta", [c_p, c_i, c_cp, c_i, i64p, ip], c_i),
    ("mace_ft_param_get_elem", [c_p, c_i, c_i64, fp, fp], c_i),
    ("mace_ft_last_error", [c_p], c_cp),
):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, res

err = ctypes.create_string_buffer(1024)
h = lib.mace_ft_create(bundle.encode(), b"full", 0, err, 1024)
if not h:
    raise RuntimeError("mace_ft_create: " + err.value.decode())


def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed: {lib.mace_ft_last_error(h).decode()}")


S, n_layers, has_lr, n_params, n_train, n_total, r_max = c_i(), c_i(), c_i(), c_i(), c_i64(), c_i64(), c_d()
check(lib.mace_ft_info(h, *(ctypes.byref(x) for x in (S, n_layers, has_lr, n_params, n_train, n_total, r_max))),
      "mace_ft_info")
meta = []
key, numel, trainable = ctypes.create_string_buffer(256), c_i64(), c_i()
for i in range(n_params.value):
    check(lib.mace_ft_param_meta(h, i, key, 256, ctypes.byref(numel), ctypes.byref(trainable)), "mace_ft_param_meta")
    meta.append([key.value.decode(), int(numel.value), bool(trainable.value)])

# n_sample trainable elements, spread as evenly over the trainable tensors as their sizes allow, drawn with the seed
train = [i for i, (_, n, t) in enumerate(meta) if t and n > 0]
take, left = {}, n_sample
for j, i in enumerate(sorted(train, key=lambda i: meta[i][1])):
    take[i] = min(meta[i][1], left // (len(train) - j))
    left -= take[i]
rng = np.random.default_rng(seed)
where = [(i, int(e)) for i in train for e in np.sort(rng.choice(meta[i][1], take[i], replace=False))]


def sample():
    v, vals = c_f(), np.empty(len(where), dtype=np.float32)
    for k, (i, e) in enumerate(where):
        check(lib.mace_ft_param_get_elem(h, i, e, ctypes.byref(v), None), "mace_ft_param_get_elem")
        vals[k] = v.value
    return vals


frames = read(xyz, ":")
z2sp = {z: i for i, z in enumerate(sorted({int(z) for a in frames for z in a.numbers}))}
graphs = [build_frame_graph(a, z2sp, r_max.value) for a in frames]
batches = [collate_graphs(graphs[k : k + 2]) for k in range(0, len(graphs), 2)]


def ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


w0, losses, loss = sample(), [], c_d()
for s in range(steps):  # finetune_cuda's default arguments at lr 5e-4 (trunk x 0.25); no stress term in this ABI
    b = batches[s % len(batches)]
    check(lib.mace_ft_zero_grad(h), "mace_ft_zero_grad")
    check(lib.mace_ft_backward_batch(
        h, b["G"], b["N"], b["E"], ptr(b["species"], c_i), ptr(b["atom_graph"], c_i), ptr(b["graph_natoms"], c_i),
        ptr(b["graph_w"], c_f), ptr(b["senders"], c_i), ptr(b["receivers"], c_i), ptr(b["vec_len"], c_f),
        ptr(b["pos64"], c_d), ptr(b["cells"], c_d), ptr(b["E_ref"], c_d), ptr(b["F_ref"], c_f),
        1.0, 100.0, 1.0, ctypes.byref(loss)), "mace_ft_backward_batch")
    check(lib.mace_ft_step(h, 5e-4, 1.25e-4, 10.0, 1e-2, 0.985), "mace_ft_step")
    losses.append(loss.value)
w = sample()
lib.mace_ft_destroy(h)
out = Path(out)
np.savez(out / "values.npz", w0=w0, w=w)
(out / "result.json").write_text(json.dumps({"meta": meta, "losses": losses, "n_sample": len(where),
                                             "has_set_optimizer": hasattr(lib, "mace_ft_set_optimizer")}))
"""


def _subprocess_short_adamw(lib, bundle, steps: int, seed: int, out) -> np.ndarray:
    """``steps`` default AdamW steps of the fine-tune library ``lib`` (strategy full, finetune_cuda's step arguments at
    lr 5e-4) on four stress-free 2x2x2 SrTiO3 frames, in a process of its own, through the old C ABI only.

    Returns 10 000 trainable parameter values after the steps, drawn with ``seed`` over every trainable tensor;
    ``out`` keeps them with the values before the steps (``values.npz``), the tensor list and the losses
    (``result.json``). The frames are written once per seed and shared by every run in the same folder."""
    frames = out.parent / f"frames-seed{seed}"
    if not (frames / "train.xyz").exists():
        frames.mkdir(parents=True, exist_ok=True)
        _write_frames(frames, bundle, 4, seed=seed, stress=False)
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([sys.executable, "-c", _SHORT_ADAMW_CHILD, str(lib), str(bundle), str(frames / "train.xyz"),
                        str(out), str(steps), str(seed), "10000"], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    v = np.load(out / "values.npz")
    assert v["w"].size == 10_000 and np.max(np.abs(v["w"] - v["w0"])) > 1e-4  # the steps moved the weights
    return v["w"].astype(np.float64)


def test_default_adamw_path_matches_base_library(sto_bundle, tmp_path):
    """The default path (adamw, no SWA, no stress data) gives the base library's (c30dc15) results within that
    library's own run-to-run spread (float atomics in the backward pass).

    Spread and difference are medians over the sample, not maxima. The maximum is set by the few elements whose
    near-zero gradient turns Adam's step around between two runs (up to 2e-4 after these 20 steps): measured over 24
    runs (12 per library, A100), two base runs differ by 3e-6 to 2.2e-4 at the maximum, so the maximum fails a third
    run of either library about every second time, and it often misses lr x 1.01. The median differences of those runs
    lie between 1e-9 and 6e-8 (base-base, new-new and base-new alike), against 5.5e-7 for lr x 1.01 and 1.5e-7 for a
    force weight x 1.01."""
    base = os.environ.get("LOUP_FT_BASE_LIB") or pytest.skip("LOUP_FT_BASE_LIB not set")
    under_test = _find_ft_library()
    assert not os.path.samefile(base, under_test), f"LOUP_FT_BASE_LIB is the library under test ({under_test})"
    run = lambda lib, tag: _subprocess_short_adamw(lib, sto_bundle, steps=20, seed=0, out=tmp_path / tag)  # noqa: E731
    b1, b2, new = run(base, "b1"), run(base, "b2"), run(under_test, "new")
    res = {t: json.loads((tmp_path / t / "result.json").read_text()) for t in ("b1", "new")}
    # the base library predates the optimizer options, so it is not a build of this tree
    assert not res["b1"]["has_set_optimizer"] and res["new"]["has_set_optimizer"]
    assert res["b1"]["meta"] == res["new"]["meta"]  # the same tensors, sizes and trainable flags, so the same sample
    spread = np.median(np.abs(b1 - b2))
    diff = np.median(np.abs(new - b1))
    print(f"default AdamW, 20 steps: median |b1-b2| {spread:.3e}, |new-b1| {diff:.3e}; "
          f"max {np.max(np.abs(b1 - b2)):.3e} / {np.max(np.abs(new - b1)):.3e}")
    assert diff <= max(spread, 1e-7), (diff, spread)
