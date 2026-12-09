"""The default CUDA fine-tune path (AdamW, no SWA, no stress data) against a released ``libloupmd_ft.so``.

``ft-stress-weights`` reworked the trainer (stress loss, SOAP, step scaling options); this checks that a default
fine-tune still takes the steps the released library takes. Set ``LOUP_FT_BASE_LIB`` to a ``libloupmd_ft.so`` built
from the release to compare with (0.0.6: ``git archive v0.0.6``, ``make mace-ft-lib``); skipped without it.

Ported from Nils Goedecke's test in #7 (``test_default_adamw_path_matches_base_library``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from ase.io import write
from gpu_support import DEFAULT_MODEL, TEST_MODEL_VARIABLE, find_model, srtio3

from loupmd import LoupEngine, ensure_loup_bundle

ft = pytest.importorskip("loupgym.finetune.cuda_backend")


@pytest.fixture(scope="module")
def sto_bundle():
    return ensure_loup_bundle(find_model(os.environ.get(TEST_MODEL_VARIABLE) or DEFAULT_MODEL), [8, 22, 38])


def _write_frames(path, bundle, n: int, seed: int = 0):
    """``n`` rattled, slightly strained 2x2x2 SrTiO3 frames labelled with the base model plus noise (energy and
    forces, no stress), written to ``path / "train.xyz"``."""
    rng = np.random.default_rng(seed)
    eng = LoupEngine(bundle, device_id=0)
    frames = []
    for k in range(n):
        at = srtio3(2)
        strain = np.eye(3) + rng.normal(0.0, 0.01, (3, 3))
        at.set_cell(at.cell.array @ (0.5 * (strain + strain.T)), scale_atoms=True)
        at.rattle(stdev=0.05, seed=seed + k)
        eng.set_system(at.numbers, at.get_masses(), skin=0.5)
        e, f = eng.evaluate(at.positions, at.cell.array)[:2]
        at.info["REF_energy"] = float(e) + rng.normal(0.0, 0.02)
        at.arrays["REF_forces"] = np.asarray(f, dtype=np.float64) + rng.normal(0.0, 0.02, (len(at), 3))
        frames.append(at)
    out = path / "train.xyz"
    write(out, frames, format="extxyz")
    return out


# A short default AdamW run through the C ABI both libraries have (create, backward_batch, step, param_get_elem),
# bound by hand: the released library has none of the newer symbols that cuda_backend._load_lib binds.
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
for s in range(steps):  # finetune_cuda's default step arguments at lr 5e-4 (trunk x 0.25); no stress in this ABI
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


def _short_adamw(lib, bundle, steps: int, seed: int, out) -> np.ndarray:
    """``steps`` default AdamW steps of the fine-tune library ``lib`` (strategy full, lr 5e-4) on four stress-free
    2x2x2 SrTiO3 frames, in a process of its own. Returns 10 000 trainable parameter values after the steps, drawn
    with ``seed`` over every trainable tensor; ``out`` keeps them with the values before the steps and the losses."""
    frames = out.parent / f"frames-seed{seed}"
    if not (frames / "train.xyz").exists():
        frames.mkdir(parents=True, exist_ok=True)
        _write_frames(frames, bundle, 4, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([sys.executable, "-c", _SHORT_ADAMW_CHILD, str(lib), str(bundle), str(frames / "train.xyz"),
                        str(out), str(steps), str(seed), "10000"], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    v = np.load(out / "values.npz")
    assert v["w"].size == 10_000 and np.max(np.abs(v["w"] - v["w0"])) > 1e-4  # the steps moved the weights
    return v["w"].astype(np.float64)


def test_default_adamw_path_matches_released_library(sto_bundle, tmp_path):
    """The default path gives the released library's results within that library's own run-to-run spread (float
    atomics in the backward pass).

    Spread and difference are medians over the sample, not maxima: the maximum is set by the few elements whose
    near-zero gradient turns Adam's step around between two runs (#7 measured up to 2e-4 after these 20 steps, A100),
    while the medians of base-base, new-new and base-new runs lie between 1e-9 and 6e-8, against 5.5e-7 for an lr
    x 1.01 and 1.5e-7 for a force weight x 1.01."""
    base = os.environ.get("LOUP_FT_BASE_LIB") or pytest.skip("LOUP_FT_BASE_LIB not set")
    try:
        under_test = ft._find_ft_library()
    except (OSError, RuntimeError) as error:
        pytest.skip(f"libloupmd_ft.so unavailable: {error}")
    assert not os.path.samefile(base, under_test), f"LOUP_FT_BASE_LIB is the library under test ({under_test})"
    run = lambda lib, tag: _short_adamw(lib, sto_bundle, steps=20, seed=0, out=tmp_path / tag)  # noqa: E731
    b1, b2, new = run(base, "b1"), run(base, "b2"), run(under_test, "new")
    res = {t: json.loads((tmp_path / t / "result.json").read_text()) for t in ("b1", "new")}
    # the released library predates the optimizer options, so it is not a build of this tree
    assert not res["b1"]["has_set_optimizer"] and res["new"]["has_set_optimizer"]
    assert res["b1"]["meta"] == res["new"]["meta"]  # the same tensors, sizes and trainable flags, so the same sample
    spread = np.median(np.abs(b1 - b2))
    diff = np.median(np.abs(new - b1))
    print(f"default AdamW, 20 steps: median |b1-b2| {spread:.3e}, |new-b1| {diff:.3e}; "
          f"max {np.max(np.abs(b1 - b2)):.3e} / {np.max(np.abs(new - b1)):.3e}; "
          f"losses b1 {res['b1']['losses'][-1]:.6g} new {res['new']['losses'][-1]:.6g}")
    assert diff <= max(spread, 1e-7), (diff, spread)
