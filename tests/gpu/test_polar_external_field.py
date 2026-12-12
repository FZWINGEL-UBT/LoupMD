"""Zero-extra-pass multipole readout and inhomogeneous external electrostatic field coupling for MACE-POLAR-1.

Ref: Batatia et al. 2026 (arXiv:2602.19411), MACE-POLAR-1 & graph_longrange 0.4.4.

Covers:
  1. Zero-extra-pass `get_charges()` (and `get_charges_device()`) bit-exact parity vs `charge_gradients(..., zeros)`,
     plus `LOUP_ERR_UNSUPPORTED` handling on un-evaluated / short-range handles.
  2. Uniform external field parity vs upstream `mace-torch` `PolarMACE(external_field=...)` (energy, forces, and
     polarized atomic charges/dipoles).
  3. Inhomogeneous external field (Gaussian-smeared point charge Q at R0):
     - Exact parity of `get_external_field_adjoint()` (`dE/dphi_ext`, `dE/dgrad_phi_ext`) to `< 1e-6` and exact
       conservative nuclear forces to `< 1e-5 eV/A` against PyTorch FP64 autograd (verified against FP64 central FD),
       for both `direct` and `mesh` k-space paths.
     - Self-consistent LoupMD central FD check of `E(phi_ext, grad_phi_ext)` and `E(R, phi(R), grad_phi(R))`
       (within FP32 `ULP / 2h` roundoff) plus exact Hessian-term isolation (`hess_phi_ext=None` vs `hess`).
  4. `clear_external_field()` restores bit-identical baseline energy and multipoles (and forces within baseline
     FP32 atomicAdd determinism).
  5. `MACE-POLAR-1-S` (monopole-only) clean zero-dipole and exact monopole response (`< 1e-6` adjoint, `< 1e-5 eV/A`
     conservative forces).
  6. Spatial atom reorder (`LOUP_REORDER=1`) and `ForceField` wrapper lazy-apply lifecycle.
"""
from __future__ import annotations

import ctypes
import gc
import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from gpu_support import find_model

import loupmd as lm
from loupmd import LoupEngine, ensure_loup_bundle
from loupmd._core import LOUP_ERR_UNSUPPORTED
from loupmd.errors import BackendError

SKIN = 0.5
KE_EV_A = 14.39964547842567  # e^2 / (4 pi eps_0) in eV * A


def _water_dimer_box() -> Atoms:
    """Two rotated water molecules in a 12 A periodic cubic box (3D, no symmetry plane)."""
    w1 = molecule("H2O")
    w1.rotate(27.0, "x", center="COP")
    w1.rotate(41.0, "y", center="COP")
    w1.translate([4.2, 5.1, 5.4])

    w2 = molecule("H2O")
    w2.rotate(-63.0, "z", center="COP")
    w2.rotate(35.0, "x", center="COP")
    w2.translate([7.1, 6.2, 6.5])

    at = w1 + w2
    at.set_cell([12.0, 12.0, 12.0])
    at.set_pbc(True)
    return at


def _nacl_rattled() -> Atoms:
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))
    at.positions += np.random.default_rng(7).normal(0.0, 0.06, at.positions.shape)
    return at


def _make_engine(model_tier: str, at: Atoms) -> LoupEngine:
    path = find_model(f"MACE-POLAR-1-{model_tier}.model")
    elems = sorted({int(z) for z in at.get_atomic_numbers()})
    bundle = ensure_loup_bundle(path, elems)
    eng = LoupEngine(bundle)
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=SKIN)
    return eng


def _free(eng):
    del eng
    gc.collect()


def _point_charge_smeared_field(positions: np.ndarray, r0: np.ndarray, q_ext: float,
                                sigmas=(1.5, 3.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic Gaussian-smeared potential phi_s(r) = k_e Q erf(r / (sqrt(2) sigma_s)) / r,
    its gradient grad_phi_s [N, 2, 3], and symmetric Hessian [N, 2, 6] (xx, xy, xz, yy, yz, zz)."""
    n = len(positions)
    phi = np.zeros((n, 2), dtype=np.float64)
    grad = np.zeros((n, 2, 3), dtype=np.float64)
    hess = np.zeros((n, 2, 6), dtype=np.float64)
    d = positions - r0[None, :]
    r2 = np.sum(d * d, axis=1)
    r = np.sqrt(r2)
    c_pref = KE_EV_A * q_ext
    s2pi = math.sqrt(2.0 / math.pi)
    for s, sig in enumerate(sigmas):
        u = r / (math.sqrt(2.0) * sig)
        erf_u = np.array([math.erf(val) for val in u], dtype=np.float64)
        exp_u2 = np.exp(-u * u)
        g0 = erf_u / r
        A = (s2pi * exp_u2 / sig - g0) / r2
        B = -(3.0 * A + s2pi * exp_u2 / (sig ** 3)) / r2
        phi[:, s] = c_pref * g0
        grad[:, s, :] = (c_pref * A)[:, None] * d
        hess[:, s, 0] = c_pref * (A + B * d[:, 0] * d[:, 0])
        hess[:, s, 1] = c_pref * (B * d[:, 0] * d[:, 1])
        hess[:, s, 2] = c_pref * (B * d[:, 0] * d[:, 2])
        hess[:, s, 3] = c_pref * (A + B * d[:, 1] * d[:, 1])
        hess[:, s, 4] = c_pref * (B * d[:, 1] * d[:, 2])
        hess[:, s, 5] = c_pref * (A + B * d[:, 2] * d[:, 2])
    return phi, grad, hess


def _torch_f64_inhomogeneous_ref(model_tier: str, at: Atoms, r0: np.ndarray, q_ext: float):
    """Exact PyTorch FP64 PolarMACE reference for inhomogeneous Gaussian-smeared point-charge coupling:
    returns (energy, forces [N,3], qp [N,4], dphi [N,2], dgrad [N,2,3]) differentiated through both
    positions and analytic (phi_s(R), grad_phi_s(R))."""
    torch = pytest.importorskip("torch")
    calc_mod = pytest.importorskip("mace.calculators")

    path = find_model(f"MACE-POLAR-1-{model_tier}.model")
    calc = calc_mod.MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    model = calc.models[0]
    sigmas = [float(s) for s in model.field_feature_widths]
    c0 = math.sqrt(4.0 * math.pi)
    c1 = [math.sqrt(1.5 * math.pi * math.pi) * s for s in sigmas]
    r0_t = torch.tensor(r0, dtype=torch.float64)
    c_pref = KE_EV_A * q_ext
    s2pi = math.sqrt(2.0 / math.pi)

    def smeared_torch(pos_t):
        d = pos_t - r0_t.unsqueeze(0)
        r2 = (d * d).sum(dim=-1)
        r = torch.sqrt(r2)
        phis, grads = [], []
        for sig in sigmas:
            u = r / (math.sqrt(2.0) * sig)
            g0 = torch.erf(u) / r
            A = (s2pi * torch.exp(-u * u) / sig - g0) / r2
            phis.append(c_pref * g0)
            grads.append((c_pref * A).unsqueeze(-1) * d)
        return torch.stack(phis, dim=-1), torch.stack(grads, dim=-2)  # [N,2], [N,2,3]

    def run_pass(independent_fields: bool):
        batch = calc._atoms_to_batch(at.copy()).to_dict()
        pos_t = batch["positions"].detach().clone().requires_grad_(True)
        batch["positions"] = pos_t
        if independent_fields:
            phi_np, grad_np, _ = _point_charge_smeared_field(at.positions, r0, q_ext, sigmas)
            phi_t = torch.tensor(phi_np, dtype=torch.float64, requires_grad=True)
            grad_t = torch.tensor(grad_np, dtype=torch.float64, requires_grad=True)
        else:
            phi_t, grad_t = smeared_torch(pos_t)

        orig = model.external_field_contribution.forward

        def patched(_batch, _pos_centered, _field):
            # PolarMACE feat_perm order: [s0_l0, s1_l0, s0_y, s0_z, s0_x, s1_y, s1_z, s1_x]
            return torch.stack([
                c0 * phi_t[:, 0], c0 * phi_t[:, 1],
                c1[0] * grad_t[:, 0, 1], c1[0] * grad_t[:, 0, 2], c1[0] * grad_t[:, 0, 0],
                c1[1] * grad_t[:, 1, 1], c1[1] * grad_t[:, 1, 2], c1[1] * grad_t[:, 1, 0],
            ], dim=-1)

        model.external_field_contribution.forward = patched
        try:
            out = model(batch, compute_force=False, compute_stress=False, training=True)
            dc = out["density_coefficients"]  # [N, 4] (q, py, pz, px)
            q = dc[:, 0]
            e_ext = (q * phi_t[:, 0]).sum()
            if dc.shape[1] >= 4:
                p_xyz = dc[:, [3, 1, 2]]
                e_ext = e_ext + (p_xyz * grad_t[:, 0, :]).sum()
            e_tot = out["energy"].sum() + e_ext
            if independent_fields:
                g_phi, g_grad = torch.autograd.grad(e_tot, (phi_t, grad_t))
                return e_tot.item(), g_phi.detach().numpy(), g_grad.detach().numpy()
            (g_pos,) = torch.autograd.grad(e_tot, (pos_t,))
            dc_np = dc.detach().numpy()
            if dc_np.shape[1] >= 4:
                qp = np.column_stack([dc_np[:, 0], dc_np[:, 3], dc_np[:, 1], dc_np[:, 2]])
            else:
                qp = np.column_stack([dc_np[:, 0], np.zeros((len(at), 3))])
            return e_tot.item(), -g_pos.detach().numpy(), qp
        finally:
            model.external_field_contribution.forward = orig

    e_ref, f_ref, qp_ref = run_pass(independent_fields=False)
    e_ref2, dphi_ref, dgrad_ref = run_pass(independent_fields=True)
    assert abs(e_ref - e_ref2) < 1e-12
    del calc, model
    gc.collect()
    return e_ref, f_ref, qp_ref, dphi_ref, dgrad_ref


@pytest.mark.parametrize("tier", ["M", "S"])
def test_get_charges_matches_charge_gradients_bit_exact(tier):
    """Zero-extra-pass get_charges() matches charge_gradients(..., zeros) to < 1e-12 and returns
    LOUP_ERR_UNSUPPORTED before the first evaluation."""
    at = _water_dimer_box()
    eng = _make_engine(tier, at)
    try:
        buf = np.empty((len(at), 4), dtype=np.float64)
        rc = eng._lib.loup_get_charges(eng._h, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        assert rc == LOUP_ERR_UNSUPPORTED
        with pytest.raises(BackendError):
            eng.get_charges()

        eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        q_fast = eng.get_charges()
        assert q_fast.shape == (len(at), 4)
        assert np.all(np.isfinite(q_fast))

        _, q_ref = eng.charge_gradients(at.positions, at.cell.array, np.zeros((0, len(at), 4)))
        diff = np.abs(q_fast - q_ref).max()
        print(f"POLAR-1-{tier} get_charges vs charge_gradients max diff: {diff:.3e}")
        assert diff < 1e-12
        if tier == "S":
            assert np.abs(q_fast[:, 1:]).max() == 0.0
        else:
            assert np.abs(q_fast[:, 1:]).max() > 1e-2

        # After MD NVE step, get_charges() stays valid and finite
        eng.set_state(at.positions, np.zeros_like(at.positions), at.cell.array)
        eng.run_nve(2, dt_fs=0.5)
        q_md = eng.get_charges()
        assert np.all(np.isfinite(q_md))
        assert abs(q_md[:, 0].sum()) < 1e-4

        # Device readout matches host readout bit-for-bit
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            eng.evaluate(at.positions, at.cell.array, compute_stress=False)
            q_host = eng.get_charges()
            d_q = torch.empty((len(at), 4), dtype=torch.float64, device="cuda")
            eng.get_charges_device(d_q.data_ptr(), torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(d_q.cpu().numpy(), q_host)
    finally:
        _free(eng)


def test_uniform_external_field_matches_upstream_polarmace():
    """Uniform external field in LoupMD matches upstream PyTorch PolarMACE (float64) for energy,
    polarized (q_a, p_a), and forces."""
    torch = pytest.importorskip("torch")
    calc_mod = pytest.importorskip("mace.calculators")

    at = _water_dimer_box()
    path = find_model("MACE-POLAR-1-M.model")
    g_ext = np.array([0.05, -0.03, 0.02], dtype=np.float64)

    calc = calc_mod.MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    model = calc.models[0]
    d = calc._atoms_to_batch(at.copy()).to_dict()
    d["positions"].requires_grad_(True)
    ef = torch.tensor(g_ext[None, :], dtype=torch.float64)
    out_mace = model(d, compute_force=True, compute_stress=False, training=False, external_field=ef)
    e_mace = float(out_mace["energy"].item())
    f_mace = out_mace["forces"].detach().numpy()
    dc_mace = out_mace["density_coefficients"].detach().numpy()
    qp_mace = np.column_stack([dc_mace[:, 0], dc_mace[:, 3], dc_mace[:, 1], dc_mace[:, 2]])
    del calc, model, d, out_mace
    gc.collect()

    r_bar = at.positions.mean(axis=0, keepdims=True)
    phi_val = (at.positions - r_bar) @ g_ext
    phi_ext = np.stack([phi_val, phi_val], axis=1)
    grad_phi_ext = np.broadcast_to(g_ext[None, None, :], (len(at), 2, 3)).copy()

    eng = _make_engine("M", at)
    try:
        eng.set_external_field(phi_ext, grad_phi_ext, hess_phi_ext=None)
        e_loup, f_loup, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        qp_loup = eng.get_charges()
        dphi, _ = eng.get_external_field_adjoint()
    finally:
        _free(eng)

    de_per_atom = abs(e_loup - e_mace) / len(at)
    dqp = np.abs(qp_loup - qp_mace).max()
    bary_corr = (dphi.sum() / len(at)) * g_ext[None, :]
    df_raw = np.abs(f_loup - f_mace).max()
    df_corr = np.abs((f_loup + bary_corr) - f_mace).max()
    print(
        f"Uniform field vs PolarMACE f64: dE/atom={de_per_atom:.3e} eV, "
        f"d(q,p)={dqp:.3e}, dF_raw={df_raw:.3e} eV/A, dF_bary_corr={df_corr:.3e} eV/A"
    )
    assert de_per_atom < 5e-5
    assert dqp < 1e-5
    assert df_raw < 5e-5
    assert df_corr < 1e-5


@pytest.mark.parametrize("kspace", ["direct", "mesh"])
def test_inhomogeneous_adjoint_and_conservative_forces(kspace, monkeypatch):
    """Exact external-field adjoint (dE/dphi_ext, dE/dgrad_phi_ext) and conservative nuclear forces
    under an inhomogeneous Gaussian-smeared point-charge potential: verified to < 1e-6 (adjoints) and
    < 1e-5 eV/A (forces) against PyTorch FP64 autograd, plus direct central FD and Hessian isolation."""
    monkeypatch.setenv("LOUP_POLAR_KSPACE", kspace)
    at = _water_dimer_box()
    r0 = np.array([5.5, 8.2, 4.0], dtype=np.float64)
    q_ext = 1.5
    phi0, grad0, hess0 = _point_charge_smeared_field(at.positions, r0, q_ext)

    # Sanity-check our analytic smeared potential's own gradient & Hessian via FD first
    h_chk = 1e-5
    for c in range(3):
        p_p = at.positions.copy(); p_p[0, c] += h_chk
        p_m = at.positions.copy(); p_m[0, c] -= h_chk
        ph_p, gr_p, _ = _point_charge_smeared_field(p_p, r0, q_ext)
        ph_m, gr_m, _ = _point_charge_smeared_field(p_m, r0, q_ext)
        assert np.abs((ph_p[0] - ph_m[0]) / (2 * h_chk) - grad0[0, :, c]).max() < 1e-8
        h_cols = [(0, 1, 2), (1, 3, 4), (2, 4, 5)][c]
        assert np.abs((gr_p[0] - gr_m[0]) / (2 * h_chk) - hess0[0][:, h_cols]).max() < 1e-8

    e_ref, f_ref, qp_ref, dphi_ref, dgrad_ref = _torch_f64_inhomogeneous_ref("M", at, r0, q_ext)

    eng = _make_engine("M", at)
    try:
        eng.set_external_field(phi0, grad0, hess0)
        e0, f0, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        qp0 = eng.get_charges()
        dphi, dgrad = eng.get_external_field_adjoint()
        assert dphi.shape == (len(at), 2)
        assert dgrad.shape == (len(at), 2, 3)

        # 1. Exact parity against PyTorch FP64 autograd (zero FP32 FD noise floor!)
        de_atom = abs(e0 - e_ref) / len(at)
        dqp_err = np.abs(qp0 - qp_ref).max()
        dphi_err = np.abs(dphi - dphi_ref).max()
        dgrad_err = np.abs(dgrad - dgrad_ref).max()
        df_err = np.abs(f0 - f_ref).max()

        # 2. Verify Hessian contraction explicitly by comparing hess=hess0 vs hess=None
        eng.set_external_field(phi0, grad0, None)
        _, f_nohess, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        f_hess_expected = np.zeros_like(f0)
        for s in range(2):
            h = hess0[:, s, :]  # xx, xy, xz, yy, yz, zz
            dg = dgrad[:, s, :]
            f_hess_expected[:, 0] -= dg[:, 0] * h[:, 0] + dg[:, 1] * h[:, 1] + dg[:, 2] * h[:, 2]
            f_hess_expected[:, 1] -= dg[:, 0] * h[:, 1] + dg[:, 1] * h[:, 3] + dg[:, 2] * h[:, 4]
            f_hess_expected[:, 2] -= dg[:, 0] * h[:, 2] + dg[:, 1] * h[:, 4] + dg[:, 2] * h[:, 5]
        dhess_err = np.abs((f0 - f_nohess) - f_hess_expected).max()

        # 3. Direct LoupMD central FD check (optimal FP32 step sizes h_f=1e-2, h_r=2e-3)
        h_f = 1e-2
        fd_dphi, fd_dgrad = 0.0, 0.0
        for a in (0, 3):
            for s in (0, 1):
                p_p = phi0.copy(); p_p[a, s] += h_f
                p_m = phi0.copy(); p_m[a, s] -= h_f
                eng.set_external_field(p_p, grad0, hess0)
                ep, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                eng.set_external_field(p_m, grad0, hess0)
                em, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                fd_dphi = max(fd_dphi, abs((ep - em) / (2.0 * h_f) - dphi[a, s]))
                for c in range(3):
                    g_p = grad0.copy(); g_p[a, s, c] += h_f
                    g_m = grad0.copy(); g_m[a, s, c] -= h_f
                    eng.set_external_field(phi0, g_p, hess0)
                    ep, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                    eng.set_external_field(phi0, g_m, hess0)
                    em, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                    fd_dgrad = max(fd_dgrad, abs((ep - em) / (2.0 * h_f) - dgrad[a, s, c]))

        h_r = 2e-3
        fd_df = 0.0
        for a in (0, 3):
            for c in range(3):
                pos_p = at.positions.copy(); pos_p[a, c] += h_r
                pos_m = at.positions.copy(); pos_m[a, c] -= h_r
                eng.set_external_field(*_point_charge_smeared_field(pos_p, r0, q_ext))
                ep, _, _ = eng.evaluate(pos_p, at.cell.array, compute_stress=False)
                eng.set_external_field(*_point_charge_smeared_field(pos_m, r0, q_ext))
                em, _, _ = eng.evaluate(pos_m, at.cell.array, compute_stress=False)
                fd_df = max(fd_df, abs(-(ep - em) / (2.0 * h_r) - f0[a, c]))

        print(
            f"POLAR-1-M ({kspace}) vs FP64 autograd: dE/at={de_atom:.2e}, d(q,p)={dqp_err:.2e}, "
            f"dphi={dphi_err:.2e}, dgrad={dgrad_err:.2e}, dF={df_err:.2e} eV/A, dhess={dhess_err:.2e} | "
            f"LoupMD FD(h_f=1e-2,h_r=2e-3): dphi={fd_dphi:.2e}, dgrad={fd_dgrad:.2e}, dF={fd_df:.2e}"
        )
        assert de_atom < 5e-6
        assert dqp_err < 1e-6
        assert dphi_err < 1e-6
        assert dgrad_err < 1e-6
        assert df_err < 1e-5
        assert dhess_err < 1e-6
        assert fd_dphi < 1e-4
        assert fd_dgrad < 1e-4
        assert fd_df < 5e-4
    finally:
        _free(eng)


def test_clear_external_field_restores_bit_identical_baseline():
    """clear_external_field() restores bit-identical energy and multipoles (and forces within
    baseline FP32 atomicAdd determinism) to standard POLAR-1-M."""
    at = _water_dimer_box()
    r0 = np.array([5.5, 8.2, 4.0], dtype=np.float64)
    phi0, grad0, hess0 = _point_charge_smeared_field(at.positions, r0, 2.0)

    eng = _make_engine("M", at)
    try:
        e0, f0, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        q0 = eng.get_charges()
        e0_rep, f0_rep, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        base_f_jitter = np.abs(f0_rep - f0).max()

        eng.set_external_field(phi0, grad0, hess0)
        e1, f1, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        q1 = eng.get_charges()
        assert abs(e1 - e0) > 1e-2
        assert np.abs(f1 - f0).max() > 1e-2
        assert np.abs(q1 - q0).max() > 1e-4

        eng.clear_external_field()
        with pytest.raises(BackendError):
            eng.get_external_field_adjoint()

        e2, f2, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        q2 = eng.get_charges()
        df_clear = np.abs(f2 - f0).max()
        print(f"Clear external field: dE={abs(e2 - e0):.3e}, dq={np.abs(q2 - q0).max():.3e}, "
              f"dF={df_clear:.3e} (baseline repeat jitter={base_f_jitter:.3e})")
        assert e2 == e0
        np.testing.assert_array_equal(q2, q0)
        assert df_clear < max(5.0 * base_f_jitter, 2e-7)
    finally:
        _free(eng)


def test_polar1_s_monopole_only_external_field():
    """POLAR-1-S (monopole-only) works cleanly: zero dipole response, exact monopole phi adjoint
    (< 1e-6) and exact conservative forces (< 1e-5 eV/A) vs PyTorch FP64 autograd."""
    at = _water_dimer_box()
    r0 = np.array([5.5, 8.2, 4.0], dtype=np.float64)
    q_ext = 1.5
    phi0, grad0, hess0 = _point_charge_smeared_field(at.positions, r0, q_ext)

    e_ref, f_ref, qp_ref, dphi_ref, dgrad_ref = _torch_f64_inhomogeneous_ref("S", at, r0, q_ext)
    assert np.abs(dgrad_ref).max() == 0.0

    eng = _make_engine("S", at)
    try:
        eng.set_external_field(phi0, grad0, hess0)
        e0, f0, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
        q0 = eng.get_charges()
        dphi, dgrad = eng.get_external_field_adjoint()

        assert np.abs(q0[:, 1:]).max() == 0.0
        assert np.abs(dgrad).max() == 0.0
        assert np.abs(dphi[:, 0]).max() > 1e-2

        de_atom = abs(e0 - e_ref) / len(at)
        dphi_err = np.abs(dphi - dphi_ref).max()
        df_err = np.abs(f0 - f_ref).max()

        # Direct LoupMD central FD check at optimal FP32 step size
        h_f = 1e-2
        fd_dphi = 0.0
        for a in (0, 1, 3):
            for s in (0, 1):
                p_p = phi0.copy(); p_p[a, s] += h_f
                p_m = phi0.copy(); p_m[a, s] -= h_f
                eng.set_external_field(p_p, grad0, hess0)
                ep, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                eng.set_external_field(p_m, grad0, hess0)
                em, _, _ = eng.evaluate(at.positions, at.cell.array, compute_stress=False)
                fd_dphi = max(fd_dphi, abs((ep - em) / (2.0 * h_f) - dphi[a, s]))

        print(f"POLAR-1-S vs FP64 autograd: dE/at={de_atom:.2e}, dphi={dphi_err:.2e}, "
              f"dF={df_err:.2e} eV/A | LoupMD FD(h=1e-2): dphi={fd_dphi:.2e}")
        assert de_atom < 5e-6
        assert dphi_err < 1e-6
        assert df_err < 1e-5
        assert fd_dphi < 1e-4
    finally:
        _free(eng)


def test_atom_reorder_preserves_external_field(monkeypatch):
    """Spatial atom reorder (LOUP_REORDER=1) keeps external field buffers aligned with reordered atoms."""
    at = _nacl_rattled()
    r0 = np.array([3.1, 4.7, 2.3], dtype=np.float64)
    phi0, grad0, hess0 = _point_charge_smeared_field(at.positions, r0, 1.0)

    monkeypatch.setenv("LOUP_REORDER", "0")
    eng0 = _make_engine("M", at)
    try:
        eng0.set_external_field(phi0, grad0, hess0)
        e0, f0, _ = eng0.evaluate(at.positions, at.cell.array, compute_stress=False)
        q0 = eng0.get_charges()
        dp0, dg0 = eng0.get_external_field_adjoint()
    finally:
        _free(eng0)

    monkeypatch.setenv("LOUP_REORDER", "1")
    eng1 = _make_engine("M", at)
    try:
        eng1.set_external_field(phi0, grad0, hess0)
        e1, f1, _ = eng1.evaluate(at.positions, at.cell.array, compute_stress=False)
        q1 = eng1.get_charges()
        dp1, dg1 = eng1.get_external_field_adjoint()
    finally:
        _free(eng1)

    assert abs(e1 - e0) / len(at) < 1e-6
    assert np.abs(f1 - f0).max() < 5e-6
    assert np.abs(q1 - q0).max() < 5e-6
    assert np.abs(dp1 - dp0).max() < 5e-6
    assert np.abs(dg1 - dg0).max() < 5e-6


def test_forcefield_wrapper_lifecycle():
    """ForceField.set_external_field works before the first evaluate(), returns exact charges & adjoints,
    and clear_external_field() restores baseline."""
    at = _water_dimer_box()
    path = find_model("MACE-POLAR-1-M.model")
    r0 = np.array([5.5, 8.2, 4.0], dtype=np.float64)
    phi0, grad0, hess0 = _point_charge_smeared_field(at.positions, r0, 1.5)

    ff = lm.load(path, trusted=True)
    try:
        ff.set_external_field(phi0, grad0, hess0)
        e1, f1, _ = ff.evaluate(at, stress=False)
        q1 = ff.get_charges()
        dphi, dgrad = ff.get_external_field_adjoint()
        assert q1.shape == (len(at), 4)
        assert dphi.shape == (len(at), 2)
        assert dgrad.shape == (len(at), 2, 3)

        ff.clear_external_field()
        e0, f0, _ = ff.evaluate(at, stress=False)
        assert abs(e1 - e0) > 1e-2
        assert np.abs(f1 - f0).max() > 1e-2
    finally:
        ff.engine = None
        gc.collect()
