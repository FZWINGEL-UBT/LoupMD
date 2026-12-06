"""The pure-CUDA fine-tuning engine (``libloupmd_ft.so``): stress, frame weights, the optimizers, the round trip.

Uses the shared test model (MACE-OMAT-0 medium unless ``LOUPMD_TEST_MODEL`` names another) on SrTiO3 frames whose
labels are the engine's own predictions plus a perturbation, so no reference data are needed. Needs a
``libloupmd_ft.so`` built from this tree (``make mace-ft-lib``, or ``LOUP_FT_LIB``)."""
from __future__ import annotations

import numpy as np
import pytest
from gpu_support import find_model, srtio3

from loupmd import LoupEngine, ensure_loup_bundle

ft = pytest.importorskip("loupgym.finetune.cuda_backend")


def _trainer(bundle, strategy="full"):
    try:
        tr = ft.CudaMaceTrainer(bundle, strategy=strategy)
    except (OSError, RuntimeError) as error:
        pytest.skip(f"libloupmd_ft.so unavailable: {error}")
    if not hasattr(tr._lib, "mace_ft_backward_batch2") or not hasattr(tr._lib, "mace_ft_set_optimizer"):
        tr.close()
        pytest.skip("libloupmd_ft.so predates the stress loss and SOAP (rebuild: make mace-ft-lib)")
    return tr


def _frames(engine, n=4, seed=0):
    """Rattled and strained SrTiO3 2x2x2 frames labelled with the engine's predictions plus noise."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = srtio3(2)
        eps = rng.normal(0.0, 0.02, (3, 3))
        a.set_cell(a.cell.array @ (np.eye(3) + 0.5 * (eps + eps.T)), scale_atoms=True)
        a.positions += rng.normal(0.0, 0.04, a.positions.shape)
        engine.set_system(a.numbers, a.get_masses(), skin=0.5)
        e, f, s = engine.evaluate(a.positions, a.cell.array, compute_stress=True)
        s = np.asarray(s, dtype=np.float64).reshape(3, 3)
        a.info["REF_energy"] = float(e) + 0.01 * len(a) * rng.normal()
        a.arrays["REF_forces"] = np.asarray(f, dtype=np.float64) + rng.normal(0.0, 0.05, (len(a), 3))
        noise = rng.normal(0.0, 2e-4, (3, 3))
        a.info["REF_stress"] = s + 0.5 * (noise + noise.T)
        out.append(a)
    return out


@pytest.fixture(scope="module")
def sto_ft():
    from gpu_support import DEFAULT_MODEL, TEST_MODEL_VARIABLE
    import os

    bundle = ensure_loup_bundle(find_model(os.environ.get(TEST_MODEL_VARIABLE) or DEFAULT_MODEL), [8, 22, 38])
    eng = LoupEngine(bundle, device_id=0)
    frames = _frames(eng)
    del eng
    z_to_sp = {z: i for i, z in enumerate(ft._bundle_species(bundle))}
    return bundle, frames, z_to_sp


def _graphs(tr, frames, z_to_sp, weights=None):
    from loupgym.data import normalize_frame

    weights = weights or [1.0] * len(frames)
    return [ft.build_frame_graph(normalize_frame(a, weight=w)[0], z_to_sp, tr.r_max) for a, w in zip(frames, weights)]


def test_stress_matches_inference_engine(sto_ft):
    bundle, frames, z_to_sp = sto_ft
    tr = _trainer(bundle)
    try:
        g = _graphs(tr, frames, z_to_sp)
        e, f, s = tr.eval_batch(ft.collate_graphs(g), compute_stress=True)
    finally:
        tr.close()
    eng = LoupEngine(bundle, device_id=0)
    off = 0
    for k, a in enumerate(frames):
        eng.set_system(a.numbers, a.get_masses(), skin=0.5)
        el, fl, sl = eng.evaluate(a.positions, a.cell.array, compute_stress=True)
        sl = np.asarray(sl, dtype=np.float64).reshape(3, 3)
        assert np.abs(s[k] - sl).max() < 2e-6 + 1e-4 * np.abs(sl).max()
        assert np.abs(f[off : off + len(a)] - fl).max() < 1e-3
        assert abs(e[k] - el) / len(a) < 5e-5
        off += len(a)


def test_weighted_loss_terms(sto_ft):
    """Engine loss terms equal the documented formula with frame weights and a frame without stress."""
    bundle, frames, z_to_sp = sto_ft
    tr = _trainer(bundle)
    try:
        w = [1.0, 0.3, 2.0, 0.7]
        g = _graphs(tr, frames, z_to_sp, w)
        g[3]["has_S"] = False
        b = ft.collate_graphs(g)
        e, f, s = tr.eval_batch(b, compute_stress=True)
        tr.zero_grad()
        we, wf, ws = 10.0, 3.0, 1e4
        loss, (le, lf, ls) = tr.backward_batch(b, we, wf, 1.0, w_s=ws, return_terms=True)
    finally:
        tr.close()
    G = len(g)
    n = np.array([x["N"] for x in g])
    ref_le = we / G * sum(w[k] * ((e[k] - g[k]["E_ref"]) / n[k]) ** 2 for k in range(G))
    off, acc = 0, 0.0
    for k in range(G):
        acc += w[k] * float(((f[off : off + n[k]] - g[k]["F_ref"]) ** 2).sum())
        off += n[k]
    ref_lf = wf * acc / (3 * n.sum())
    ref_ls = ws / G * sum(w[k] * float(((s[k] - g[k]["S_ref"].reshape(3, 3)) ** 2).mean()) for k in range(3))
    assert le == pytest.approx(ref_le, rel=1e-4)
    assert lf == pytest.approx(ref_lf, rel=1e-4)
    assert ls == pytest.approx(ref_ls, rel=1e-4)
    assert loss == pytest.approx(le + lf + ls, rel=1e-6)


def test_stress_gradient_finite_differences(sto_ft):
    """d(loss)/dW of the stress term along a random direction per tensor, against central differences."""
    bundle, frames, z_to_sp = sto_ft
    tr = _trainer(bundle)
    try:
        g = _graphs(tr, frames[:2], z_to_sp, [1.0, 0.4])
        b = ft.collate_graphs(g)
        params = [(i, nm, n) for i, nm, n, t in tr.list_params() if t and n > 0]
        rng = np.random.default_rng(1)
        picks = [params[0], params[len(params) // 2], params[-1]]
        for i, name, n in picks:
            v0, _ = tr.get_param(i, n)
            d = rng.normal(size=n).astype(np.float32)
            d *= max(float(np.sqrt(np.mean(v0.astype(np.float64) ** 2))), 1e-3) / np.linalg.norm(d) * np.sqrt(n)
            tr.zero_grad()
            tr.backward_batch(b, 0.0, 0.0, 1.0, w_s=1e5)
            _, grad = tr.get_param(i, n)
            ana = float(np.dot(grad.astype(np.float64), d))
            vals = []
            for h in (3e-3, -3e-3):
                tr.set_param(i, v0 + h * d)
                tr.zero_grad()
                vals.append(tr.backward_batch(b, 0.0, 0.0, 1.0, w_s=1e5))
            tr.set_param(i, v0)
            fd = (vals[0] - vals[1]) / 6e-3
            assert ana == pytest.approx(fd, rel=0.05, abs=1e-3 * abs(fd) + 1e-6), name
    finally:
        tr.close()


def test_no_stress_path_unchanged(sto_ft):
    """With w_s = 0 the stress-capable entry point gives the original loss and gradients."""
    bundle, frames, z_to_sp = sto_ft
    tr = _trainer(bundle)
    try:
        b = ft.collate_graphs(_graphs(tr, frames, z_to_sp, [1.0, 0.5, 1.5, 1.0]))
        i, _, n, _ = next(p for p in tr.list_params() if p[3] and p[2] > 0)
        tr.zero_grad()
        l_old = tr.backward_batch(b, 1.0, 100.0, 1.0)
        g_old = tr.get_param(i, n)[1].copy()
        tr.zero_grad()
        l_new, _ = tr.backward_batch(b, 1.0, 100.0, 1.0, w_s=0.0, return_terms=True)
        g_new = tr.get_param(i, n)[1].copy()
    finally:
        tr.close()
    assert l_new == pytest.approx(l_old, rel=1e-6)
    assert np.abs(g_new - g_old).max() <= 1e-4 * np.abs(g_old).max() + 1e-12


def test_soap_with_identity_bases_is_adam(sto_ft):
    """SOAP without a preconditioned side is Adam: same updates as the Adam path for every tensor."""
    bundle, frames, z_to_sp = sto_ft
    common = dict(soap_b1=0.9, adam_b1=0.9, soap_b2=0.99, adam_b2=0.99, soap_lr_mult=1.0, cautious=0, amsgrad=0)
    deltas = []
    for cfg in (dict(soap_max_dim=1, **common), dict(min_soap_side=10**9, **common)):
        tr = _trainer(bundle)
        try:
            tr.set_optimizer("soap", **cfg)
            b = ft.collate_graphs(_graphs(tr, frames, z_to_sp))
            plist = [(i, n) for i, _, n, t in tr.list_params() if t and n > 0]
            p0 = {i: tr.get_param(i, n)[0].astype(np.float64) for i, n in plist}
            for _ in range(2):
                tr.zero_grad()
                tr.backward_batch(b, 1.0, 100.0, 1.0, w_s=1e3)
                tr.step(1e-3, 2.5e-4, max_grad_norm=10.0, anchor_weight=1e-2, ema_decay_cap=0.985)
            deltas.append({i: tr.get_param(i, n)[0].astype(np.float64) - p0[i] for i, n in plist})
            info = tr.optimizer_info()
        finally:
            tr.close()
        assert info["kind"] == 1
    for i in deltas[0]:
        a, s = deltas[1][i], deltas[0][i]
        scale = max(np.abs(a).max(), 1e-30)
        assert np.mean(np.abs(a - s) > 1e-3 * scale) < 1e-3, i


def test_soap_trains_and_round_trips(sto_ft, tmp_path):
    """A short SOAP fine-tune with stress and weights: finite, better than zero-shot, exported bundle passes the
    libloupmd.so parity gate including stress."""
    bundle, frames, _ = sto_ft
    try:
        res = ft.finetune_cuda(model=bundle, train_data=frames, valid_data=frames[:2], output=tmp_path / "ft",
                               strategy="full", epochs=4, lr=2e-3, recipe="soap", energy_weight=10.0,
                               force_weight=100.0, stress_weight=1e4, batch_size=2, grad_accum=1, e0_fit="fractions",
                               best_metric="val_loss", eval_every=1, frame_sampling=True, verbose=False)
    except RuntimeError as error:
        if "libloupmd_ft" in str(error):
            pytest.skip(str(error))
        raise
    rep = res.report
    assert rep["gate_passed"], rep["gate_metrics"]
    assert rep["gate_metrics"]["dS_max_ev_a3"] is not None
    assert rep["settings"]["optimizer_info"]["soap_blocks"] > 0
    assert rep["valid_metrics"]["loss"] < rep["after_e0_val"]["loss"]


def test_long_range_model_refuses_stress(tmp_path):
    bundle = ensure_loup_bundle(find_model("MACE-POLAR-1-S.model"), [1, 8])
    tr = _trainer(bundle, strategy="readout")
    try:
        assert tr.has_lr and not tr.supports_stress
        from ase.build import molecule

        a = molecule("H2O")
        a.center(vacuum=6.0)
        a.pbc = True
        a.info["REF_energy"] = 0.0
        a.arrays["REF_forces"] = np.zeros((3, 3))
        a.info["REF_stress"] = np.zeros((3, 3))
        z_to_sp = {z: i for i, z in enumerate(ft._bundle_species(bundle))}
        b = ft.collate_graphs([ft.build_frame_graph(a, z_to_sp, tr.r_max)])
        with pytest.raises(RuntimeError, match="stress is not supported for long-range"):
            tr.backward_batch(b, 1.0, 1.0, 1.0, w_s=1.0)
    finally:
        tr.close()
