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
    """d(loss)/dW of the stress term per tensor against Richardson-extrapolated central differences, along a direction
    half random, half the gradient (a purely random direction in a 10^5-dimensional tensor is nearly orthogonal to the
    gradient, and the difference's truncation error then exceeds the derivative)."""
    bundle, frames, z_to_sp = sto_ft
    tr = _trainer(bundle)

    def loss():
        tr.zero_grad()
        return tr.backward_batch(b, 0.0, 0.0, 1.0, w_s=1e5)

    try:
        g = _graphs(tr, frames[:2], z_to_sp, [1.0, 0.4])
        b = ft.collate_graphs(g)
        params = [(i, nm, n) for i, nm, n, t in tr.list_params() if t and n > 0]
        # tensors the loss reaches (the species embedding, and for MACE-OMAT-0 layer 0's linear_up and message linear,
        # enter only folded into layer 0's first_C0 tables, so their gradients are exactly zero)
        loss()
        params = [p for p in params if np.any(tr.get_param(p[0], p[2])[1] != 0)]
        rng = np.random.default_rng(1)
        picks = [params[0], params[len(params) // 2], params[-1]]
        for i, name, n in picks:
            loss()
            v0, grad = tr.get_param(i, n)
            v0, grad = v0.copy(), grad.astype(np.float64)
            r = rng.normal(size=n)
            d = grad / np.linalg.norm(grad) + r / np.linalg.norm(r)
            d *= max(float(np.sqrt(np.mean(v0.astype(np.float64) ** 2))), 1e-3) / np.linalg.norm(d) * np.sqrt(n)
            ana = float(np.dot(grad, d))

            def cd(h):
                vals = []
                for s in (h, -h):
                    tr.set_param(i, (v0 + s * d).astype(np.float32))
                    vals.append(loss())
                tr.set_param(i, v0)
                return (vals[0] - vals[1]) / (2 * h)

            fd = (4 * cd(1.5e-3) - cd(3e-3)) / 3
            assert ana == pytest.approx(fd, rel=0.02), name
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
    assert l_new == pytest.approx(l_old, rel=1e-5)  # float32 atomic sums: run-to-run ~1e-6
    assert np.abs(g_new - g_old).max() <= 1e-4 * np.abs(g_old).max() + 1e-12


def test_soap_with_identity_bases_is_adam(sto_ft):
    """SOAP without a preconditioned side is Adam: same updates as the Adam path for every tensor."""
    bundle, frames, z_to_sp = sto_ft
    common = dict(soap_b1=0.9, adam_b1=0.9, soap_b2=0.99, adam_b2=0.99, soap_lr_mult=1.0, cautious=0, amsgrad=0)
    deltas = []
    for cfg in (dict(soap_max_dim=1, soap_split=0, **common), dict(min_soap_side=10**9, **common)):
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


def test_soap_tiles_match_numpy_reference(sto_ft):
    """soap_split cuts sides above soap_max_dim into tiles, every side rotated; driven with chosen gradients, a tile's
    steps equal a float64 SOAP that takes the trainer's bases (statistics, rotations, Adam step, rotate-back)."""
    bundle, _, _ = sto_ft
    tr = _trainer(bundle)
    if not hasattr(tr._lib, "mace_ft_soap_block"):
        tr.close()
        pytest.skip("libloupmd_ft.so predates the SOAP diagnostics")
    b1 = b2 = 0.95
    lr, every, eps = 1e-3, 3, 1e-8
    try:
        tr.set_optimizer("soap", soap_b1=b1, soap_b2=b2, soap_every=every, soap_max_dim=32, soap_split=1, eps=eps,
                         soap_lr_mult=1.0, cautious=0, amsgrad=0, lr_scale_mode=2)
        info = tr.optimizer_info()
        assert info["max_block_side"] <= 32 and info["preconditioned_sides"] == 2 * info["soap_blocks"]
        blk = next(b for b in (tr.soap_block(k) for k in range(info["soap_blocks"])) if b["m"] >= 16 and b["n"] >= 16)
        numel = {i: n for i, _, n, t in tr.list_params()}[blk["param"]]
        m, n = blk["m"], blk["n"]
        ix = blk["off"] + np.arange(m)[:, None] * blk["xi"] + np.arange(n)[None, :] * blk["xj"]
        rng = np.random.default_rng(3)
        A = rng.normal(size=(m, m)) / np.sqrt(m)
        B = rng.normal(size=(n, n)) / np.sqrt(n)
        M = np.zeros((m, n)); V = np.zeros((m, n)); L = np.zeros((m, m)); R = np.zeros((n, n))
        Qm, Qn = np.eye(m), np.eye(n)
        tr.zero_grad()
        rels = []
        for t in range(1, 13):
            G = (1e-3 * A @ rng.normal(size=(m, n)) @ B).astype(np.float32)
            g = np.zeros(numel, np.float32)
            g[ix] = G
            tr.set_grad(blk["param"], g)
            p0 = tr.get_param(blk["param"], numel)[0][ix].astype(np.float64)
            tr.step(lr, lr, max_grad_norm=0.0, anchor_weight=0.0, ema_decay_cap=0.985)
            p1 = tr.get_param(blk["param"], numel)[0][ix].astype(np.float64)
            Gd = G.astype(np.float64)
            M = b1 * M + (1 - b1) * Gd
            L = b2 * L + (1 - b2) * Gd @ Gd.T
            R = b2 * R + (1 - b2) * Gd.T @ Gd
            if (t - 1) % every == 0:
                now = next(b for b in (tr.soap_block(k) for k in range(info["soap_blocks"]))
                           if b["param"] == blk["param"] and b["off"] == blk["off"])
                assert np.abs(now["Lm"] - L).max() <= 1e-5 * np.abs(L).max()
                Qm, Qn = now["Qm"].astype(np.float64), now["Qn"].astype(np.float64)
                assert np.abs(Qm.T @ Qm - np.eye(m)).max() < 1e-3
            gt = Qm.T @ Gd @ Qn
            V = b2 * V + (1 - b2) * gt * gt
            u = (Qm.T @ M @ Qn / (1 - b1**t)) / (np.sqrt(V / (1 - b2**t)) + eps)
            ref = -lr * Qm @ u @ Qn.T
            rels.append(float(np.linalg.norm(p1 - p0 - ref) / np.linalg.norm(ref)))
    finally:
        tr.close()
    # step 1 is a sign step (V = gt^2, so u = gt / (|gt| + eps) elementwise): float32 rounding of the rotation flips
    # the signs of near-zero rotated entries, a few percent of the update; from step 2 on the moments average it out
    assert np.median(rels) < 1e-4 and rels[0] < 5e-2 and max(rels[1:]) < 2e-2, rels


def test_soap_trains_and_round_trips(sto_ft, tmp_path):
    """A short SOAP fine-tune with stress and weights: finite, better than zero-shot, exported bundle passes the
    libloupmd.so parity gate including stress."""
    bundle, frames, _ = sto_ft
    try:
        res = ft.finetune_cuda(model=bundle, train_data=frames, valid_data=frames[:2], output=tmp_path / "ft",
                               strategy="full", epochs=6, recipe="soap", energy_weight=10.0,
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
    ot = rep["optimizer_time"]  # the SOAP steps timed on the GPU, a share of the training batches
    assert ot["steps"] > 0 and ot["ms_per_step"] > 0 and 0 < ot["share_of_batches"] < 1
    assert rep["valid_metrics"]["loss"] < rep["after_e0_val"]["loss"]


def _short_run(bundle, frames, out, **kw):
    try:
        return ft.finetune_cuda(model=bundle, train_data=frames, valid_data=frames[:2], output=out, strategy="full",
                                energy_weight=10.0, force_weight=100.0, stress_weight=1e4, batch_size=2, grad_accum=1,
                                eval_every=1, verbose=False, **kw)
    except RuntimeError as error:
        if "libloupmd_ft" in str(error):
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("recipe", ["legacy", "soap"])
def test_radial_bias_rows_stay_frozen(sto_ft, tmp_path, recipe):
    """0.0.5's frozen layer-0 radial-bias rows (an energy step at r_max when nonzero) stay at zero with AdamW and with
    SOAP, which rotates whole blocks and so moves zero-gradient elements unless they are put back."""
    from pathlib import Path

    from loupgym.finetune.repair import _bias_rows, _entries, cutoff_bias

    bundle, frames, _ = sto_ft
    data = Path(bundle).read_bytes()
    if not _bias_rows(data, _entries(data)):
        pytest.skip("the test model has no folded layer-0 radial table")
    assert cutoff_bias(bundle)["bias_max"] == 0.0
    res = _short_run(bundle, frames, tmp_path / "ft", epochs=3, recipe=recipe)
    rep = cutoff_bias(res.bundle_path)
    assert rep["bias_max"] == 0.0 and not rep["discontinuous"], rep


def test_swa_stage_averages_and_round_trips(sto_ft, tmp_path, monkeypatch):
    """--swa-epochs on the CUDA backend: the SWA epochs run after the main ones at the SWA lr, are scored on the
    running average, and the average is the exported bundle (which passes the parity gate). The weights saved as the
    result are the mean of the three per-epoch snapshots, and differ from each of them."""
    bundle, frames, _ = sto_ft
    snapshots, saved = [], []
    add, save = ft._SwaAverage.add, ft.CudaMaceTrainer.save

    def recording_add(self):
        snapshots.append([self.tr.get_param(i, n)[0].copy() for i, n in self.params])
        add(self)

    def recording_save(self, out_path, use_ema=True):
        if not use_ema:  # the SWA result first, then the export after the E0 polish (readout strategy)
            saved.append([self.get_param(i, n)[0].copy() for i, _, n, t in self.list_params() if t])
        save(self, out_path, use_ema=use_ema)

    monkeypatch.setattr(ft._SwaAverage, "add", recording_add)
    monkeypatch.setattr(ft.CudaMaceTrainer, "save", recording_save)
    res = _short_run(bundle, frames, tmp_path / "ft", epochs=3, swa_epochs=3, swa_lr=2e-4)
    rep = res.report
    assert rep["final_weights"] == "swa_average"
    assert len(snapshots) == 3 and len(saved) == 2
    moved = 0
    for k, out in enumerate(saved[0]):
        snaps = np.stack([np.asarray(sn[k], dtype=np.float64) for sn in snapshots])
        mean = snaps.mean(axis=0)
        np.testing.assert_allclose(out, mean, rtol=0, atol=1e-7 + 1e-6 * float(np.max(np.abs(mean))))
        moved += int(np.max(np.abs(snaps[0] - snaps[2])) > 0)
    assert moved > 0  # the SWA epochs moved the weights, so the mean is not one snapshot
    assert rep["settings"]["swa_epochs"] == 3 and rep["settings"]["swa_lr"] == pytest.approx(2e-4)
    stages = [(h["epoch"], h["stage"]) for h in rep["history"]]
    assert stages == [(1, "main"), (2, "main"), (3, "main"), (4, "swa"), (5, "swa"), (6, "swa")]
    assert all(h["lr"] == pytest.approx(2e-4) for h in rep["history"] if h["stage"] == "swa")
    assert rep["best_ep"] <= 3
    assert rep["gate_passed"], rep["gate_metrics"]
    assert np.isfinite(rep["valid_metrics"]["f_mev"])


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
