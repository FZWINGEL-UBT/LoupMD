#!/usr/bin/env python3
"""Pure-NumPy/SciPy real-bundle analysis for LoupMD v0.0.11:

  1. Order 3 — Corrected Shared Radial Basis Screen (Plan Section 8):
     - Exact CUBIC_PACKED8 encode/decode + PackErrTracker (matching src/generic.cu & src/model.hpp).
     - Exact modular rank over F_p (p = 2^31 - 1) on raw dyadic & decoded tables:
       joint [4*I, 1280] vs per-path [4*I, 128].
     - Endpoint-constrained joint SVD reserving V0 for exact endpoint values & d/dr,
       fitting remaining (r - d) directions on [W; lambda*W'; lambda*W*sqrt(h(h+1))/r].
     - Exact Bernstein error certification (value, d/dr, radial-tangential norm, join
       discontinuities) and full PackErrTracker guard (5e-4) for exact FP32 and split-half.
     - Periodic SrTiO3 tile-fill & logical HBM traffic crossover (0 / 0.05 / 0.08 / 0.15 / 0.20 A).
  2. Section 9 — Real L0 Identity-Half Basis Conditioning Probe:
     - Ordered-pair C0[l][t, s] conditioning (unpivoted, per-receiver-pivoted, per-pair-pivoted),
       FP32 forward & transpose error amplification, dynamic range, and table duplication.
  3. Order 5 (static lower bound) — L1 Channel-Map Transfer Gram Spectrum G_a.

Zero torch / zero CUDA imports: reads LOUPC001 .loup bundles directly.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import qr as scipy_qr

# --------------------------------------------------------------------------- .loup reader (pure NumPy)
MAGIC = b"LOUPC001"
END = b"LOUPEND\0"
_CODES = {0: np.dtype("<f4"), 1: np.dtype("<f8"), 2: np.dtype("<i4"), 3: np.dtype("u1")}


def read_bundle(path: str | Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    if data[:8] != MAGIC or data[-8:] != END:
        raise ValueError(f"{path}: not a LOUPC001 bundle")
    pos = 8
    (n,) = struct.unpack_from("<I", data, pos)
    pos += 4
    out: dict[str, np.ndarray] = {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<H", data, pos)
        pos += 2
        name = data[pos : pos + ln].decode()
        pos += ln
        dt, nd = struct.unpack_from("<BB", data, pos)
        pos += 2
        dims = struct.unpack_from("<" + "Q" * nd, data, pos)
        pos += 8 * nd
        dtype = _CODES[dt]
        count = int(np.prod(dims)) if nd else 1
        out[name] = np.frombuffer(data, dtype=dtype, count=count, offset=pos).reshape(dims).copy()
        pos += count * dtype.itemsize
    if pos != len(data) - 8:
        raise ValueError(f"{path}: size mismatch")
    meta = dict(line.split("=", 1) for line in out.pop("meta").tobytes().decode().splitlines() if line)
    return meta, out


# --------------------------------------------------------------------------- paths & grid helpers
def conv_paths(lmax_x: int) -> list[tuple[int, int, int]]:
    paths = []
    for l1 in range(lmax_x + 1):
        p1 = (-1) ** l1
        for l2 in range(4):
            p2 = (-1) ** l2
            for l3 in range(abs(l1 - l2), min(l1 + l2, 3) + 1):
                if p1 * p2 == (-1) ** l3:
                    paths.append((l1, l2, l3))
    return sorted(paths, key=lambda p: p[2])


def grid_intervals(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-interval (r0, r1, inv_h) arrays of length total_intervals."""
    r0s, r1s, ihs = [], [], []
    for a, b, n in grid:
        ni = int(round(float(n)))
        h = (float(b) - float(a)) / ni
        idx = np.arange(ni, dtype=np.float64)
        r0s.append(float(a) + idx * h)
        r1s.append(float(a) + (idx + 1.0) * h)
        ihs.append(np.full(ni, ni / (float(b) - float(a)), dtype=np.float64))
    return np.concatenate(r0s), np.concatenate(r1s), np.concatenate(ihs)


def monomial_t_to_centered_s(cf: np.ndarray) -> np.ndarray:
    """Convert c0 + c1*t + c2*t^2 + c3*t^3 (t in [0,1]) to a0 + a1*s + a2*s^2 + a3*s^3 (s = t-0.5)."""
    c = cf.astype(np.float64)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    a0 = c0 + 0.5 * c1 + 0.25 * c2 + 0.125 * c3
    a1 = c1 + c2 + 0.75 * c3
    a2 = c2 + 1.5 * c3
    a3 = c3
    return np.stack([a0, a1, a2, a3], axis=-1)


def centered_s_to_monomial_t(a: np.ndarray) -> np.ndarray:
    """Inverse of monomial_t_to_centered_s: s = t - 0.5 -> powers of t in [0,1]."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    c0 = a0 - 0.5 * a1 + 0.25 * a2 - 0.125 * a3
    c1 = a1 - a2 + 0.75 * a3
    c2 = a2 - 1.5 * a3
    c3 = a3
    return np.stack([c0, c1, c2, c3], axis=-1)


# --------------------------------------------------------------------------- Exact CUBIC_PACKED8 + PackErrTracker
K_PACKED_MAX_REL_ERR = 5e-4
K_PACKED_PHYS_R = 1.0


def _max_abs_cubic_vec(c0, c1, c2, c3, lo, hi):
    """Vectorized exact max |c0 + c1*s + c2*s^2 + c3*s^3| over s in [lo, hi]."""
    f_lo = np.abs(c0 + lo * (c1 + lo * (c2 + lo * c3)))
    f_hi = np.abs(c0 + hi * (c1 + hi * (c2 + hi * c3)))
    m = np.maximum(f_lo, f_hi)
    A = 3.0 * c3
    B = 2.0 * c2
    C = c1
    has_A = A != 0.0
    disc = np.where(has_A, B * B - 4.0 * A * C, -1.0)
    pos = has_A & (disc >= 0.0)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    safe_A = np.where(pos, 2.0 * A, 1.0)
    for sign in (1.0, -1.0):
        s = np.where(pos, (-B + sign * sqrt_d) / safe_A, lo - 1.0)
        inside = pos & (s > lo) & (s < hi)
        val = np.abs(c0 + s * (c1 + s * (c2 + s * c3)))
        m = np.where(inside, np.maximum(m, val), m)
    lin = (~has_A) & (B != 0.0)
    s_lin = np.where(lin, -C / np.where(lin, B, 1.0), lo - 1.0)
    in_lin = lin & (s_lin > lo) & (s_lin < hi)
    val_lin = np.abs(c0 + s_lin * (c1 + s_lin * (c2 + s_lin * c3)))
    m = np.where(in_lin, np.maximum(m, val_lin), m)
    return m


def _max_abs_quad_vec(d0, d1, d2, lo, hi):
    """Vectorized exact max |d0 + d1*s + d2*s^2| over s in [lo, hi]."""
    f_lo = np.abs(d0 + lo * (d1 + lo * d2))
    f_hi = np.abs(d0 + hi * (d1 + hi * d2))
    m = np.maximum(f_lo, f_hi)
    has_d2 = d2 != 0.0
    s = np.where(has_d2, -d1 / np.where(has_d2, 2.0 * d2, 1.0), lo - 1.0)
    inside = has_d2 & (s > lo) & (s < hi)
    val = np.abs(d0 + s * (d1 + s * d2))
    return np.where(inside, np.maximum(m, val), m)


def pack_err_tracker(a_ref: np.ndarray, a_cand: np.ndarray, r0: np.ndarray, inv_h: np.ndarray) -> dict:
    """Exact replica of loup::PackErrTracker (src/model.hpp) over [P, I, Q, 4] centered-s cubics."""
    assert a_ref.shape == a_cand.shape and a_ref.ndim == 4 and a_ref.shape[-1] == 4
    P, I, Q, _ = a_ref.shape
    d = a_cand - a_ref
    s_phys = np.maximum(-0.5, (K_PACKED_PHYS_R - r0) * inv_h - 0.5)  # [I]
    ih_b = inv_h[None, :, None]  # [1, I, 1]

    res = {}
    for region_name, use_phys in (("all", False), ("physical", True)):
        if use_phys:
            mask_iv = s_phys < 0.5
            lo = s_phys[mask_iv][None, :, None]
            ar = a_ref[:, mask_iv, :, :]
            dr = d[:, mask_iv, :, :]
            ih = ih_b[:, mask_iv, :]
        else:
            lo = np.full((1, I, 1), -0.5, dtype=np.float64)
            ar = a_ref
            dr = d
            ih = ih_b
        hi = 0.5
        v_max = _max_abs_cubic_vec(ar[..., 0], ar[..., 1], ar[..., 2], ar[..., 3], lo, hi).max(axis=(0, 1))
        s_max = (ih * _max_abs_quad_vec(ar[..., 1], 2.0 * ar[..., 2], 3.0 * ar[..., 3], lo, hi)).max(axis=(0, 1))
        ve_max = _max_abs_cubic_vec(dr[..., 0], dr[..., 1], dr[..., 2], dr[..., 3], lo, hi).max(axis=(0, 1))
        se_max = (ih * _max_abs_quad_vec(dr[..., 1], 2.0 * dr[..., 2], 3.0 * dr[..., 3], lo, hi)).max(axis=(0, 1))
        v_rel = np.where(v_max > 0.0, ve_max / np.where(v_max > 0.0, v_max, 1.0), 0.0)
        s_rel = np.where(s_max > 0.0, se_max / np.where(s_max > 0.0, s_max, 1.0), 0.0)
        worst_v_col = int(np.argmax(v_rel))
        worst_s_col = int(np.argmax(s_rel))
        res[region_name] = {
            "val_rel": float(v_rel[worst_v_col]),
            "val_col": worst_v_col,
            "slope_rel": float(s_rel[worst_s_col]),
            "slope_col": worst_s_col,
            "rel": float(max(v_rel[worst_v_col], s_rel[worst_s_col])),
            "v_max_per_col": v_max,
            "s_max_per_col": s_max,
        }
    res["rel"] = max(res["all"]["rel"], res["physical"]["rel"])
    return res


def encode_decode_packed8(raw_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Exact CUBIC_PACKED8 encode/decode matching src/generic.cu L1310-1394.

    raw_t: [P, I, Q, 4] float32 monomial-t cubics (excluding density column).
    Returns:
      a_orig: [P, I, Q, 4] float64 centered-s cubics
      a_deq:  [P, I, Q, 4] float64 dequantized centered-s cubics (exact dyadics)
      exp_u:  (ei, signed_q) dict for exact modular dyadic representation
      info:   dict(emin, emax)
    """
    a_orig = monomial_t_to_centered_s(raw_t)
    a0, a1, a2, a3 = a_orig[..., 0], a_orig[..., 1], a_orig[..., 2], a_orig[..., 3]
    top = np.maximum(
        np.maximum(np.abs(a0), np.abs(a1) * 256.0),
        np.maximum(np.abs(a2) * 16384.0, np.abs(a3) * 524288.0),
    )
    nz = top > 0.0
    exps = np.where(nz, np.floor(np.log2(np.where(nz, top, 1.0))).astype(np.int64) + 1, 1000000)
    if np.any(nz):
        emin = int(exps[nz].min())
        emax = int(exps[nz].max())
    else:
        emin = emax = 0
    if emax - emin > 31:
        emin = emax - 31
    ei = np.where((exps == 1000000) | (exps < emin), emin, exps)

    specs = ((0, 20), (8, 19), (14, 12), (19, 8))
    a_deq = np.empty_like(a_orig)
    q_signed = np.empty(a_orig.shape, dtype=np.int64)
    q_exps = np.empty(a_orig.shape, dtype=np.int64)
    for k, (sh, nb) in enumerate(specs):
        lim = (1 << (nb - 1)) - 1
        e_shift = ei - sh - nb + 1
        step = np.ldexp(1.0, e_shift)
        # Match C++ std::llround (round half away from zero)
        ratio = a_orig[..., k] / step
        q = np.where(ratio >= 0.0, np.floor(ratio + 0.5), np.ceil(ratio - 0.5)).astype(np.int64)
        q = np.clip(q, -lim, lim)
        q_signed[..., k] = q
        q_exps[..., k] = e_shift
        a_deq[..., k] = q.astype(np.float64) * step

    # Expanded float4 storage (src/generic.cu L1386-1387): exact float32 of deq(u, ei, 0, nb) * 2^{-sh}
    # Since nb <= 20 < 24 mantissa bits of float32, float32 cast is exact!
    return a_orig, a_deq, (q_signed, q_exps), {"emin": emin, "emax": emax}


# --------------------------------------------------------------------------- Exact Modular Rank mod (2^31 - 1)
MOD_P = (1 << 31) - 1  # 2147483647 (Mersenne prime, 2^31 == 1 mod p)


def dyadic_to_modp(q_int: np.ndarray, exp2: np.ndarray) -> np.ndarray:
    """Exact map of q_int * 2^exp2 into F_p (p = 2^31 - 1) using 2^31 == 1 mod p."""
    e_mod = np.mod(exp2, 31).astype(np.int64)
    pow2 = (np.int64(1) << e_mod) % MOD_P
    q_mod = np.mod(q_int.astype(np.int64), MOD_P)
    return (q_mod * pow2) % MOD_P


def float32_to_modp(arr: np.ndarray) -> np.ndarray:
    """Exact map of finite IEEE-754 float32 values into F_p (p = 2^31 - 1)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    m, e = np.frexp(a)  # a = m * 2^e, m in [0.5, 1) with <= 24 bits
    # Multiply mantissa by 2^24 to get exact integer; adjust exponent by -24
    q = np.rint(np.ldexp(m.astype(np.float64), 24)).astype(np.int64)
    exp2 = e.astype(np.int64) - 24
    return dyadic_to_modp(q, exp2)


def modp_rank(mat: np.ndarray) -> int:
    """Exact rank of an integer matrix over F_p (p = 2^31 - 1) via Gaussian elimination."""
    A = np.mod(mat.astype(np.int64), MOD_P)
    if A.shape[0] > A.shape[1]:
        A = A.T.copy()
    else:
        A = A.copy()
    m, n = A.shape
    rank = 0
    for col in range(n):
        if rank >= m:
            break
        # Find pivot
        nz = np.flatnonzero(A[rank:, col])
        if nz.size == 0:
            continue
        piv = rank + int(nz[0])
        if piv != rank:
            A[[rank, piv]] = A[[piv, rank]]
        inv_p = pow(int(A[rank, col]), MOD_P - 2, MOD_P)
        A[rank, col:] = (A[rank, col:] * inv_p) % MOD_P
        if rank + 1 < m:
            factors = A[rank + 1 :, col]
            mask = factors != 0
            if np.any(mask):
                sub_rows = np.flatnonzero(mask) + (rank + 1)
                f = factors[mask][:, None]
                A[sub_rows, col:] = (A[sub_rows, col:] - f * A[rank, col:]) % MOD_P
        rank += 1
    return rank


# --------------------------------------------------------------------------- Bernstein bounds & radial-tangential cert
def cubic_t_to_bernstein(c_t: np.ndarray) -> np.ndarray:
    """Convert monomial-t cubics [..., 4] on [0, 1] to Bernstein controls [..., 4]."""
    c0, c1, c2, c3 = c_t[..., 0], c_t[..., 1], c_t[..., 2], c_t[..., 3]
    b0 = c0
    b1 = c0 + c1 / 3.0
    b2 = c0 + (2.0 * c1 + c2) / 3.0
    b3 = c0 + c1 + c2 + c3
    return np.stack([b0, b1, b2, b3], axis=-1)


def bernstein_bounds(delta_c_t: np.ndarray, r0_w: np.ndarray, inv_h_w: np.ndarray, path_h: np.ndarray) -> dict:
    """Exact cubic Bernstein upper bounds on |eps|, |eps'|, and local derivative norm.

    delta_c_t: [I_w, Q, 4] residual cubic in t in [0, 1].
    path_h:    [Q] harmonic degree h_k for each column.
    """
    b = cubic_t_to_bernstein(delta_c_t)  # [I_w, Q, 4]
    val_bnd = np.abs(b).max(axis=-1)  # [I_w, Q]
    db = np.diff(b, axis=-1)  # [I_w, Q, 3]
    slope_bnd = (3.0 * inv_h_w[:, None]) * np.abs(db).max(axis=-1)  # [I_w, Q]
    # Angular tangential norm term: sqrt(h(h+1)) * |eps| / r_min_of_interval
    r_min = np.maximum(r0_w, 1e-12)[:, None]
    hh1 = (path_h * (path_h + 1.0))[None, :]
    local_grad_bnd = np.sqrt(slope_bnd ** 2 + hh1 * (val_bnd / r_min) ** 2)
    return {
        "max_val_abs": float(val_bnd.max()),
        "max_slope_abs": float(slope_bnd.max()),
        "max_local_grad_abs": float(local_grad_bnd.max()),
        "val_per_col": val_bnd.max(axis=0),
        "slope_per_col": slope_bnd.max(axis=0),
        "local_grad_per_col": local_grad_bnd.max(axis=0),
    }


def split_half_quantize(M: np.ndarray, shift: int = 10) -> tuple[np.ndarray, dict]:
    """Emulate split-half H + 2^{-s} L in FP16 with overflow check."""
    M64 = M.astype(np.float64)
    H = M64.astype(np.float16).astype(np.float64)
    rem = (M64 - H) * float(1 << shift)
    L = rem.astype(np.float16).astype(np.float64)
    rec = H + L * (2.0 ** (-shift))
    overflow = bool((~np.isfinite(H)).any() or (~np.isfinite(L)).any())
    return rec, {"shift": shift, "overflow": overflow, "max_abs_H": float(np.abs(H).max()), "max_abs_L": float(np.abs(L).max())}


# --------------------------------------------------------------------------- Endpoint-constrained joint SVD (Plan Sec 8)
def window_rel_err(
    a_ref_win: np.ndarray,
    a_cand_win: np.ndarray,
    inv_h_win: np.ndarray,
    v_phys_max: np.ndarray,
    s_phys_max: np.ndarray,
) -> dict:
    """Exact max value/slope error on window [P, Iw, Q, 4] relative to full physical-region column peaks."""
    d = a_cand_win - a_ref_win
    lo = -0.5
    hi = 0.5
    ih = inv_h_win[None, :, None]
    ve_max = _max_abs_cubic_vec(d[..., 0], d[..., 1], d[..., 2], d[..., 3], lo, hi).max(axis=(0, 1))
    se_max = (ih * _max_abs_quad_vec(d[..., 1], 2.0 * d[..., 2], 3.0 * d[..., 3], lo, hi)).max(axis=(0, 1))
    v_rel = np.where(v_phys_max > 0.0, ve_max / np.where(v_phys_max > 0.0, v_phys_max, 1.0), 0.0)
    s_rel = np.where(s_phys_max > 0.0, se_max / np.where(s_phys_max > 0.0, s_phys_max, 1.0), 0.0)
    return {
        "val_rel": float(v_rel.max()),
        "slope_rel": float(s_rel.max()),
        "rel": float(max(v_rel.max(), s_rel.max())),
    }


def endpoint_constrained_joint_fit(
    c_t_win: np.ndarray,
    r0_win: np.ndarray,
    r1_win: np.ndarray,
    inv_h_win: np.ndarray,
    path_h: np.ndarray,
    ranks: list[int],
    lam: float = 0.2,
    col_scale: np.ndarray | None = None,
    n_quad: int = 4,
    ep_zero_tol: float = 1e-6,
) -> dict:
    """Fit shared radial basis V [Q, r] on a contiguous window [I_w, Q, 4] (monomial-t).

    Steps 4 & 5 of Plan Section 8:
      - Reserve V0 for exact value & physical d/dr at both ends (r_a^+, r_b^-) across all Q columns.
      - Fit remaining r - d directions via direct SVD of J - (J V0) V0^T,
        where J stacks quadrature-weighted [W; lam * W'; lam * W * sqrt(h(h+1))/r].
      - Optional col_scale [Q] scales columns during SVD (preserving exact endpoints via scaled V0).
    """
    Iw, Q, _ = c_t_win.shape
    c64 = c_t_win.astype(np.float64)
    h_w = 1.0 / inv_h_win

    # Optional positive column weights (e.g., 1 / global peak per col)
    s_col = np.ones(Q, dtype=np.float64) if col_scale is None else col_scale.astype(np.float64)
    inv_s_col = 1.0 / np.where(s_col > 0.0, s_col, 1.0)

    # Step 4: endpoint rows [4, Q] in weighted metric
    w_a = c64[0, :, 0]
    dw_a = c64[0, :, 1] * inv_h_win[0]
    w_b = c64[-1, :, 0] + c64[-1, :, 1] + c64[-1, :, 2] + c64[-1, :, 3]
    dw_b = (c64[-1, :, 1] + 2.0 * c64[-1, :, 2] + 3.0 * c64[-1, :, 3]) * inv_h_win[-1]
    E_raw = np.stack([w_a, dw_a, w_b, dw_b], axis=0)  # [4, Q]
    ep_norms = [float(np.linalg.norm(E_raw[i])) for i in range(4)]

    E_scaled = E_raw * s_col[None, :]
    # Drop numerically vanishing endpoint rows (e.g. smooth cutoff w(r_max)=w'(r_max)=0 with ~1e-9 f32 spline noise)
    ep_max_scaled = [float(np.max(np.abs(E_scaled[i]))) for i in range(4)]
    keep_ep = [i for i in range(4) if ep_max_scaled[i] > ep_zero_tol]
    if keep_ep:
        _, sv_e, vt_e = np.linalg.svd(E_scaled[keep_ep], full_matrices=False)
        tol_e = 1e-12 * max(float(sv_e[0]), 1e-30)
        d = int(np.sum(sv_e > tol_e))
        V0 = vt_e[:d, :].T.copy()  # [Q, d], orthonormal columns
    else:
        sv_e = np.array([], dtype=np.float64)
        d = 0
        V0 = np.zeros((Q, 0), dtype=np.float64)

    # Step 5: Gauss-Legendre quadrature over every interval in the window
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    tq = 0.5 * (gl_x + 1.0)  # [n_quad] in (0, 1)
    wq = 0.5 * gl_w          # sums to 1

    # Evaluate W(r) and W'(r) at all Iw * n_quad points
    # Shape: [Iw, n_quad, Q]
    p0 = np.ones_like(tq)
    p1 = tq
    p2 = tq * tq
    p3 = p2 * tq
    B_val = np.stack([p0, p1, p2, p3], axis=-1)              # [n_quad, 4]
    B_drv = np.stack([np.zeros_like(tq), p0, 2.0 * p1, 3.0 * p2], axis=-1)

    W_q = np.einsum("iqk,mk->imq", c64, B_val)               # [Iw, n_quad, Q]
    dW_q = np.einsum("iqk,mk->imq", c64, B_drv) * inv_h_win[:, None, None]
    r_q = r0_win[:, None] + h_w[:, None] * tq[None, :]       # [Iw, n_quad]
    sqrt_mu = np.sqrt(h_w[:, None] * wq[None, :])[:, :, None]  # [Iw, n_quad, 1]

    sqrt_hh1 = np.sqrt(path_h * (path_h + 1.0))[None, None, :]  # [1, 1, Q]
    J0 = (sqrt_mu * W_q * s_col[None, None, :]).reshape(-1, Q)
    J1 = (lam * sqrt_mu * dW_q * s_col[None, None, :]).reshape(-1, Q)
    J2 = (lam * sqrt_mu * (W_q / r_q[:, :, None]) * sqrt_hh1 * s_col[None, None, :]).reshape(-1, Q)
    J = np.vstack([J0, J1, J2])  # [3 * Iw * n_quad, Q]

    # Project out V0 cleanly
    if d > 0:
        J_perp = J - (J @ V0) @ V0.T
    else:
        J_perp = J
    # Use economy SVD on J_perp (direct, never squaring condition number; when rows << cols this is fast)
    if J_perp.shape[0] > J_perp.shape[1]:
        # QR compression: R has exact same right singular vectors and singular values without squaring kappa!
        R_q = np.linalg.qr(J_perp, mode="r")
        _, sv_j, vt_j = np.linalg.svd(R_q, full_matrices=False)
    else:
        _, sv_j, vt_j = np.linalg.svd(J_perp, full_matrices=False)

    # Coefficient matrix [4*Iw, Q] in scaled coordinates for projection
    C_mat = np.transpose(c64, (0, 2, 1)).reshape(4 * Iw, Q)  # [4*Iw, Q]
    C_scaled = C_mat * s_col[None, :]

    out_ranks = {}
    for r in ranks:
        if r < d:
            out_ranks[r] = {"feasible": False, "d": d}
            continue
        k_free = min(r - d, vt_j.shape[0])
        if k_free > 0:
            V1 = vt_j[:k_free, :].T.copy()
            # Reorthogonalize against V0 (twice for numerical safety)
            if d > 0:
                V1 -= V0 @ (V0.T @ V1)
                V1 -= V0 @ (V0.T @ V1)
            V1, _ = np.linalg.qr(V1, mode="reduced")
            V = np.hstack([V0, V1]) if d > 0 else V1
        else:
            V = V0.copy()
        r_eff = V.shape[1]
        # Exact projection in scaled coordinates, then unscale back to raw coefficients:
        # C_hat_scaled = (C_scaled @ V) @ V^T  =>  F = C_scaled @ V, V_dec = diag(1/s_col) @ V
        F_mat = C_scaled @ V                     # [4*Iw, r_eff]
        V_dec = V * inv_s_col[:, None]           # [Q, r_eff]
        C_hat = F_mat @ V_dec.T                  # [4*Iw, Q]
        c_hat_win = np.transpose(C_hat.reshape(Iw, 4, Q), (0, 2, 1))  # [Iw, Q, 4]

        # Check endpoint exactness (join continuity at r_a and r_b)
        ep_err_a = float(np.max(np.abs(c_hat_win[0, :, 0] - w_a)))
        ep_err_da = float(np.max(np.abs(c_hat_win[0, :, 1] * inv_h_win[0] - dw_a)))
        ep_err_b = float(np.max(np.abs(c_hat_win[-1].sum(axis=-1) - w_b)))
        ep_err_db = float(
            np.max(np.abs((c_hat_win[-1, :, 1] + 2 * c_hat_win[-1, :, 2] + 3 * c_hat_win[-1, :, 3]) * inv_h_win[-1] - dw_b))
        )
        # Internal knot jump discontinuity of reconstructed spline vs original spline
        if Iw > 1:
            orig_jump_v = np.abs(c64[:-1].sum(axis=-1) - c64[1:, :, 0]).max()
            hat_jump_v = np.abs(c_hat_win[:-1].sum(axis=-1) - c_hat_win[1:, :, 0]).max()
            orig_jump_d = np.abs(
                (c64[:-1, :, 1] + 2 * c64[:-1, :, 2] + 3 * c64[:-1, :, 3]) * inv_h_win[:-1, None]
                - c64[1:, :, 1] * inv_h_win[1:, None]
            ).max()
            hat_jump_d = np.abs(
                (c_hat_win[:-1, :, 1] + 2 * c_hat_win[:-1, :, 2] + 3 * c_hat_win[:-1, :, 3]) * inv_h_win[:-1, None]
                - c_hat_win[1:, :, 1] * inv_h_win[1:, None]
            ).max()
        else:
            orig_jump_v = hat_jump_v = orig_jump_d = hat_jump_d = 0.0

        # Split-half quantized evaluation of F_mat @ V_dec^T (both F and V_dec split-half with s=10)
        # Balance norms between F_mat and V_dec via column scaling so both fit comfortably in FP16
        f_scale = np.maximum(np.max(np.abs(F_mat), axis=0), 1e-12)
        v_scale = np.maximum(np.max(np.abs(V_dec), axis=0), 1e-12)
        bal = np.sqrt(v_scale / f_scale)
        F_bal = F_mat * bal[None, :]
        V_bal = V_dec / bal[None, :]
        F_sh, f_qinfo = split_half_quantize(F_bal, shift=10)
        V_sh, v_qinfo = split_half_quantize(V_bal, shift=10)
        C_hat_sh = F_sh @ V_sh.T
        c_hat_sh_win = np.transpose(C_hat_sh.reshape(Iw, 4, Q), (0, 2, 1))

        out_ranks[r] = {
            "feasible": True,
            "d": d,
            "r_eff": r_eff,
            "c_hat_win": c_hat_win,
            "c_hat_sh_win": c_hat_sh_win,
            "ep_err": [ep_err_a, ep_err_da, ep_err_b, ep_err_db],
            "orig_internal_jump": [float(orig_jump_v), float(orig_jump_d)],
            "hat_internal_jump": [float(hat_jump_v), float(hat_jump_d)],
            "f_qinfo": f_qinfo,
            "v_qinfo": v_qinfo,
        }

    return {
        "d_endpoint": d,
        "ep_norms": ep_norms,
        "sv_endpoint": [float(x) for x in sv_e],
        "sv_residual_top16": [float(x) for x in sv_j[:16]],
        "ranks": out_ranks,
    }


def run_order3_screen(bundle_path: Path, label: str, windows_r: list[float], ranks: list[int]) -> dict:
    meta, tens = read_bundle(bundle_path)
    S = int(meta["S"])
    pair_sym = int(meta.get("L1.pair_sym", "1"))
    Cx = int(meta["L1.C_x"])
    n_paths = int(meta["L1.n_paths"])
    Q = n_paths * Cx
    paths = conv_paths(int(meta["L1.lmax_x"]))
    path_h = np.repeat([p[1] for p in paths], Cx).astype(np.float64)

    grid = tens["L1.grid"]
    r0, r1, inv_h = grid_intervals(grid)
    spline_all = tens["L1.spline"]  # [Ptab, I, Q+1, 4]
    raw_t = spline_all[:, :, :Q, :]
    Ptab, I_tot, _, _ = raw_t.shape

    a_orig, a_deq, (q_signed, q_exps), pack_info = encode_decode_packed8(raw_t)
    base_pack = pack_err_tracker(a_orig, a_deq, r0, inv_h)
    v_phys_max = base_pack["physical"]["v_max_per_col"]
    s_phys_max = base_pack["physical"]["s_max_per_col"]

    # Also compute exact packed-vs-raw check at endpoints and midpoints
    c_deq_t = centered_s_to_monomial_t(a_deq)

    print(f"\n================ ORDER 3 REAL-BUNDLE SCREEN: {label} ================")
    print(f"Bundle: {bundle_path.name}  S={S} pair_sym={pair_sym} Ptab={Ptab} I={I_tot} Q={Q} ({n_paths}x{Cx})")
    print(f"Baseline CUBIC_PACKED8: emin={pack_info['emin']} emax={pack_info['emax']}  "
          f"all_rel={base_pack['all']['rel']:.3e} (val {base_pack['all']['val_rel']:.3e}, slope {base_pack['all']['slope_rel']:.3e})  "
          f"phys_rel={base_pack['physical']['rel']:.3e} (val {base_pack['physical']['val_rel']:.3e}, slope {base_pack['physical']['slope_rel']:.3e})  "
          f"guard={K_PACKED_MAX_REL_ERR:.1e}")

    report = {
        "label": label,
        "bundle": str(bundle_path),
        "S": S,
        "pair_sym": pair_sym,
        "Ptab": Ptab,
        "I": I_tot,
        "Q": Q,
        "pack_info": pack_info,
        "baseline_pack_rel": base_pack["rel"],
        "baseline_phys_rel": base_pack["physical"]["rel"],
        "windows": {},
    }

    # Build candidate windows: 2-slab control + requested cutoffs [r_start, 6.0] + last band
    win_specs = [("2-slab_ctrl", I_tot - 2, I_tot)]
    for rs in windows_r:
        idx = int(np.searchsorted(r0, rs, side="left"))
        if idx > 0 and abs(r0[idx - 1] - rs) < abs(r0[idx] - rs):
            idx -= 1
        win_specs.append((f"[{r0[idx]:.3f},6.000]", idx, I_tot))

    for wname, i0, i1 in win_specs:
        Iw = i1 - i0
        r_lo, r_hi = float(r0[i0]), float(r1[i1 - 1])
        print(f"\n--- Window {wname}: intervals [{i0}..{i1}) Iw={Iw} r=[{r_lo:.4f}, {r_hi:.4f}] A ---")

        # 1. Exact modular ranks (pair 0 and worst/min/max across all pairs)
        mod_raw_joint, mod_deq_joint = [], []
        mod_raw_path_max, mod_deq_path_max = [], []
        mod_raw_path_min, mod_deq_path_min = [], []
        for pr in range(Ptab):
            # Raw dyadic [Iw, Q, 4] -> [Iw, 4, Q] -> [4*Iw, Q]
            raw_m = float32_to_modp(np.transpose(raw_t[pr, i0:i1], (0, 2, 1)).reshape(4 * Iw, Q))
            deq_m = dyadic_to_modp(
                np.transpose(q_signed[pr, i0:i1], (0, 2, 1)).reshape(4 * Iw, Q),
                np.transpose(q_exps[pr, i0:i1], (0, 2, 1)).reshape(4 * Iw, Q),
            )
            mod_raw_joint.append(modp_rank(raw_m))
            mod_deq_joint.append(modp_rank(deq_m))
            if pr == 0:
                # Per-path ranks for pair 0
                rp = [modp_rank(raw_m[:, k * Cx : (k + 1) * Cx]) for k in range(n_paths)]
                dp = [modp_rank(deq_m[:, k * Cx : (k + 1) * Cx]) for k in range(n_paths)]
                mod_raw_path_min, mod_raw_path_max = min(rp), max(rp)
                mod_deq_path_min, mod_deq_path_max = min(dp), max(dp)
                pair0_path_ranks = rp

        print(f"  Exact mod-p rank (max possible {min(4*Iw, Q)}): "
              f"joint_raw={mod_raw_joint}  joint_deq={mod_deq_joint}  "
              f"pair0_per_path_raw={pair0_path_ranks} (min={mod_raw_path_min}, max={mod_raw_path_max})")

        # 2. Endpoint-constrained joint SVD (unweighted AND column-peak-normalized!)
        # Test both per-pair independent shared basis V_pr [1280, r] AND cross-pair single basis!
        win_res = {
            "i0": i0, "i1": i1, "Iw": Iw, "r_lo": r_lo, "r_hi": r_hi,
            "mod_rank_raw_joint": mod_raw_joint,
            "mod_rank_deq_joint": mod_deq_joint,
            "mod_rank_pair0_per_path": pair0_path_ranks,
            "per_pair_unweighted": {},
            "per_pair_colnorm": {},
            "per_path_independent_r8": {},
        }

        # Column normalization matching PackErrTracker physical denominator: 1 / max(v_max, 0.2*s_max)
        col_norm = 1.0 / np.maximum(np.maximum(v_phys_max, 0.2 * s_phys_max), 1e-12)

        for mode_name, cscale in (("per_pair_unweighted", None), ("per_pair_colnorm", col_norm)):
            # Fit every pair, track worst over all pairs!
            fits = [
                endpoint_constrained_joint_fit(
                    raw_t[pr, i0:i1], r0[i0:i1], r1[i0:i1], inv_h[i0:i1], path_h,
                    ranks=ranks, lam=0.2, col_scale=cscale,
                )
                for pr in range(Ptab)
            ]
            d_list = [f["d_endpoint"] for f in fits]
            ep_b_max = max(max(f["ep_norms"][2], f["ep_norms"][3]) for f in fits)
            print(f"  [{mode_name}] endpoint rank d per pair = {d_list}, max |w,w'(r_max)| = {ep_b_max:.2e}")
            for r in ranks:
                if not all(f["ranks"][r]["feasible"] for f in fits):
                    continue
                # Assemble ONLY the window [Ptab, Iw, Q, 4] for fast exact error evaluation!
                a_orig_w = a_orig[:, i0:i1]
                a_cand_w = np.empty_like(a_orig_w)
                a_cand_sh_w = np.empty_like(a_orig_w)
                worst_bern_v_rel = 0.0
                worst_bern_s_rel = 0.0
                worst_bern_local_g = 0.0
                worst_ep_err = 0.0
                sh_overflow = False
                for pr in range(Ptab):
                    fr = fits[pr]["ranks"][r]
                    c_hat = fr["c_hat_win"]
                    c_hat_sh = fr["c_hat_sh_win"]
                    a_cand_w[pr] = monomial_t_to_centered_s(c_hat)
                    a_cand_sh_w[pr] = monomial_t_to_centered_s(c_hat_sh)
                    # Exact Bernstein bounds on the window residual
                    bb = bernstein_bounds(c_hat - raw_t[pr, i0:i1].astype(np.float64), r0[i0:i1], inv_h[i0:i1], path_h)
                    bv_rel = float(np.max(bb["val_per_col"] / np.maximum(v_phys_max, 1e-30)))
                    bs_rel = float(np.max(bb["slope_per_col"] / np.maximum(s_phys_max, 1e-30)))
                    worst_bern_v_rel = max(worst_bern_v_rel, bv_rel)
                    worst_bern_s_rel = max(worst_bern_s_rel, bs_rel)
                    worst_bern_local_g = max(worst_bern_local_g, bb["max_local_grad_abs"])
                    worst_ep_err = max(worst_ep_err, max(fr["ep_err"]))
                    sh_overflow = sh_overflow or fr["f_qinfo"]["overflow"] or fr["v_qinfo"]["overflow"]

                pe_fit = window_rel_err(a_orig_w, a_cand_w, inv_h[i0:i1], v_phys_max, s_phys_max)
                pe_sh = window_rel_err(a_orig_w, a_cand_sh_w, inv_h[i0:i1], v_phys_max, s_phys_max)
                total_phys_rel = max(base_pack["physical"]["rel"], pe_sh["rel"])
                verdict = "PASS" if total_phys_rel <= K_PACKED_MAX_REL_ERR and not sh_overflow else "FAIL"
                print(
                    f"    rank={r:2d}: fit_phys_rel={pe_fit['rel']:.3e} "
                    f"(v={pe_fit['val_rel']:.2e}, s={pe_fit['slope_rel']:.2e}) | "
                    f"Bern_phys=(v={worst_bern_v_rel:.2e}, s={worst_bern_s_rel:.2e}) | "
                    f"sh_win={pe_sh['rel']:.3e} TOTAL(sh+pack)={total_phys_rel:.3e} | "
                    f"ep={worst_ep_err:.1e} ovf={int(sh_overflow)} -> {verdict}"
                )
                win_res[mode_name][str(r)] = {
                    "fit_phys_rel": pe_fit["rel"],
                    "fit_phys_val_rel": pe_fit["val_rel"],
                    "fit_phys_slope_rel": pe_fit["slope_rel"],
                    "bern_phys_val_rel": worst_bern_v_rel,
                    "bern_phys_slope_rel": worst_bern_s_rel,
                    "bern_max_local_grad": worst_bern_local_g,
                    "sh_win_phys_rel": pe_sh["rel"],
                    "total_sh_pack_phys_rel": total_phys_rel,
                    "ep_err_max": worst_ep_err,
                    "sh_overflow": sh_overflow,
                    "pass_5e4": verdict == "PASS",
                }

        # 3. Also compare independent per-path rank-8 (the old screen.py metric) so we see the exact gap!
        a_indep_w = np.empty_like(a_orig[:, i0:i1])
        for pr in range(Ptab):
            for k in range(n_paths):
                sl = slice(k * Cx, (k + 1) * Cx)
                f_k = endpoint_constrained_joint_fit(
                    raw_t[pr, i0:i1, sl, :], r0[i0:i1], r1[i0:i1], inv_h[i0:i1],
                    path_h[sl], ranks=[8], lam=0.2, col_scale=col_norm[sl],
                )
                if f_k["ranks"][8]["feasible"]:
                    a_indep_w[pr, :, sl, :] = monomial_t_to_centered_s(f_k["ranks"][8]["c_hat_win"])
                else:
                    a_indep_w[pr, :, sl, :] = a_orig[pr, i0:i1, sl, :]
        pe_indep = window_rel_err(a_orig[:, i0:i1], a_indep_w, inv_h[i0:i1], v_phys_max, s_phys_max)
        print(f"  [control: 10 INDEPENDENT per-path rank-8 bases, colnorm] fit_phys_rel={pe_indep['rel']:.3e} "
              f"(v={pe_indep['val_rel']:.2e}, s={pe_indep['slope_rel']:.2e})")
        win_res["per_path_independent_r8"] = {
            "fit_phys_rel": pe_indep["rel"],
            "fit_phys_val_rel": pe_indep["val_rel"],
            "fit_phys_slope_rel": pe_indep["slope_rel"],
        }

        # 4. Also check single basis shared across ALL pairs at rank 8 (Plan Sec 8 Step 4 check)
        if Ptab > 1 and Iw <= 40:
            c_allp = np.transpose(raw_t[:, i0:i1, :, :], (1, 0, 2, 3)).reshape(Iw, Ptab * Q, 4)
            ph_allp = np.tile(path_h, Ptab)
            cn_allp = np.tile(col_norm, Ptab)
            f_allp = endpoint_constrained_joint_fit(
                c_allp, r0[i0:i1], r1[i0:i1], inv_h[i0:i1], ph_allp, ranks=[8, 12, 16], lam=0.2, col_scale=cn_allp,
            )
            print(f"  [cross-pair SINGLE basis across all {Ptab} pairs] endpoint rank d={f_allp['d_endpoint']}", end="")
            for r_cp in (8, 12, 16):
                if f_allp["ranks"][r_cp]["feasible"]:
                    ch_cp = f_allp["ranks"][r_cp]["c_hat_win"].reshape(Iw, Ptab, Q, 4).transpose(1, 0, 2, 3)
                    pe_cp = window_rel_err(a_orig[:, i0:i1], monomial_t_to_centered_s(ch_cp), inv_h[i0:i1], v_phys_max, s_phys_max)
                    print(f"  r={r_cp}:{pe_cp['rel']:.2e}", end="")
            print()

        report["windows"][wname] = win_res

    # 5. Knot sweep in [2.5, 6.0]: find widest contiguous suffix [r*, 6.0] passing 5e-4 at rank 8 (per-pair colnorm)
    print(f"\n--- Suffix Sweep at Rank 8 (per-pair colnorm, exact + split-half+pack <= 5e-4) ---")
    last_band_start = int(np.searchsorted(r0, 2.5, side="left"))
    sweep_rows = []
    test_starts = sorted(set(
        [I_tot - 2, I_tot - 3, I_tot - 4, I_tot - 6, I_tot - 8, I_tot - 10, I_tot - 12,
         I_tot - 16, I_tot - 20, I_tot - 24, I_tot - 32, I_tot - 40, I_tot - 48, I_tot - 64]
    ))
    test_starts = [i for i in test_starts if i >= last_band_start and i < I_tot]
    widest_pass = None
    for i0 in reversed(test_starts):
        Iw = I_tot - i0
        a_cand_w = np.empty_like(a_orig[:, i0:I_tot])
        a_sh_w = np.empty_like(a_orig[:, i0:I_tot])
        ovf = False
        for pr in range(Ptab):
            f = endpoint_constrained_joint_fit(
                raw_t[pr, i0:I_tot], r0[i0:I_tot], r1[i0:I_tot], inv_h[i0:I_tot],
                path_h, ranks=[8], lam=0.2, col_scale=col_norm,
            )
            fr = f["ranks"][8]
            a_cand_w[pr] = monomial_t_to_centered_s(fr["c_hat_win"])
            a_sh_w[pr] = monomial_t_to_centered_s(fr["c_hat_sh_win"])
            ovf = ovf or fr["f_qinfo"]["overflow"] or fr["v_qinfo"]["overflow"]
        pe_fit = window_rel_err(a_orig[:, i0:I_tot], a_cand_w, inv_h[i0:I_tot], v_phys_max, s_phys_max)["rel"]
        pe_sh = window_rel_err(a_orig[:, i0:I_tot], a_sh_w, inv_h[i0:I_tot], v_phys_max, s_phys_max)["rel"]
        pe_tot = max(base_pack["physical"]["rel"], pe_sh)
        ok = (pe_tot <= K_PACKED_MAX_REL_ERR) and (not ovf)
        if ok:
            widest_pass = (float(r0[i0]), Iw, pe_fit, pe_tot)
        sweep_rows.append({"i0": i0, "r_lo": float(r0[i0]), "Iw": Iw, "fit_rel": pe_fit, "sh_rel": pe_sh, "tot_rel": pe_tot, "pass": ok})
        print(f"  Iw={Iw:3d} r=[{r0[i0]:.3f}, 6.000]: fit_phys={pe_fit:.3e}  sh_win={pe_sh:.3e}  tot(sh+pack)={pe_tot:.3e}  {'PASS' if ok else 'FAIL'}", flush=True)
        if pe_fit > 10.0 * K_PACKED_MAX_REL_ERR and Iw >= 16:
            break
    report["rank8_suffix_sweep"] = sweep_rows
    report["rank8_widest_pass"] = widest_pass
    return report


# --------------------------------------------------------------------------- Tile Fill & HBM Crossover (SrTiO3)
def srtio3_tile_fill_screen(r_cuts: list[float]) -> dict:
    """Periodic 10x10x10 SrTiO3 (5,000 atoms) tile fill at 0 / 0.05 / 0.08 / 0.15 / 0.20 A RMS."""
    print("\n================ SrTiO3 5,000-ATOM TILE FILL & HBM CROSSOVER ================")
    n = 10
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=np.float64)
    # Species indices: O=0, Ti=1, Sr=2 (matches sorted atomic numbers 8, 22, 38)
    basis_sp = np.array([2, 1, 0, 0, 0], dtype=np.int32)
    grid_ijk = np.stack(np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij"), axis=-1).reshape(-1, 3)
    base_frac = (grid_ijk[:, None, :] + basis[None, :, :]).reshape(-1, 3) / n  # [5000, 3]
    species = np.tile(basis_sp, n ** 3)  # [5000]
    N = len(species)
    r_max = 6.0

    configs = [
        ("ideal_0K", 3.905, 0.00),
        ("300K_rms0.05", 3.905, 0.05),
        ("300K_rms0.08", 3.905, 0.08),
        ("1800K_rms0.15_a3.96", 3.960, 0.15),
        ("1800K_rms0.20_a3.96", 3.960, 0.20),
    ]
    results = {}
    for name, a_lat, rms in configs:
        L = n * a_lat
        rng = np.random.default_rng(42)
        pos = base_frac * L
        if rms > 0.0:
            pos = (pos + rng.normal(0.0, rms, size=pos.shape)) % L

        # Fast vectorized cell-list / all-pairs in chunks (N=5000 -> 5000x5000/10 chunks is ~0.3s in NumPy!)
        rc2 = r_max * r_max
        deg = np.zeros(N, dtype=np.int32)
        # Per-receiver-and-sender-species tail counts for each r_cut
        tail_counts = {rc: np.zeros((N, 3), dtype=np.int32) for rc in r_cuts}
        tail_counts_split = {rc: np.zeros((N, 3, 2), dtype=np.int32) for rc in r_cuts}
        chunk = 250
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            diff = pos[i0:i1, None, :] - pos[None, :, :]  # [chunk, N, 3]
            diff -= L * np.round(diff / L)
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            valid = (d2 > 1e-12) & (d2 < rc2)
            deg[i0:i1] = valid.sum(axis=1)
            r = np.sqrt(np.where(valid, d2, 0.0))
            for rc in r_cuts:
                rmid = 0.5 * (rc + r_max)
                m = valid & (r >= rc)
                m_lo = m & (r < rmid)
                m_hi = m & (r >= rmid)
                for s in range(3):
                    sm = (species == s)[None, :]
                    tail_counts[rc][i0:i1, s] = (m & sm).sum(axis=1)
                    tail_counts_split[rc][i0:i1, s, 0] = (m_lo & sm).sum(axis=1)
                    tail_counts_split[rc][i0:i1, s, 1] = (m_hi & sm).sum(axis=1)

        E_tot = int(deg.sum())
        pad8 = int((((deg + 7) // 8) * 8).sum())
        pad16 = int((((deg + 15) // 16) * 16).sum())
        print(f"\n  Config {name}: E={E_tot:,}  pad8={pad8:,} ({100*E_tot/pad8:.1f}%)  pad16={pad16:,} ({100*E_tot/pad16:.1f}%)")
        cfg_res = {"E": E_tot, "pad8": pad8, "pad16": pad16, "shells": {}}
        for rc in r_cuts:
            cnt = tail_counts[rc]  # [N, 3]
            E_tail = int(cnt.sum())
            tiles8 = int(((cnt + 7) // 8).sum())
            tiles16 = int(((cnt + 15) // 16).sum())
            use8 = E_tail / max(tiles8, 1)
            use16 = E_tail / max(tiles16, 1)
            # Split in half at midpoint
            cs = tail_counts_split[rc]
            t8_split = int(((cs + 7) // 8).sum())
            fill_split = 100.0 * E_tail / max(8 * t8_split, 1)
            # Logical HBM traffic for tail (1,280 cols):
            # Stock packed-fwd (8 B) + expanded-bwd (16 B) = 24 B/edge-col
            # Stock packed-fwd (8 B) + packed-bwd (8 B) = 16 B/edge-col
            # Rank-8 split-half decoder: 8 * 4 B = 32 B/tile-col per pass -> 64 B/tile-col joint
            gb_stock_exp = E_tail * 1280 * 24 / 1e9
            gb_stock_pk = E_tail * 1280 * 16 / 1e9
            gb_r8_tile8 = tiles8 * 1280 * 64 / 1e9
            gb_r8_tile16 = tiles16 * 1280 * 64 / 1e9
            # Histogram of remainder edges in partial tiles (1..7)
            underfilled_tiles = int(((cnt > 0) & (cnt < 8)).sum())
            print(
                f"    r>={rc:.2f} A: tail={E_tail:7,d} ({100*E_tail/E_tot:5.2f}%) | "
                f"tiles8={tiles8:6,d} (use={use8:.2f}/8={100*use8/8:.1f}%, split2={fill_split:.1f}%) | "
                f"HBM: stock(pk+exp)={gb_stock_exp:.2f} GB, stock(pk+pk)={gb_stock_pk:.2f} GB, "
                f"r8-tile8={gb_r8_tile8:.2f} GB ({gb_r8_tile8/max(gb_stock_exp,1e-9):.2f}x), "
                f"r8-tile16={gb_r8_tile16:.2f} GB"
            )
            cfg_res["shells"][f"{rc:.2f}"] = {
                "E_tail": E_tail, "frac": E_tail / E_tot,
                "tiles8": tiles8, "use8": use8, "fill8_pct": 100.0 * use8 / 8.0,
                "fill8_split2_pct": fill_split, "tiles16": tiles16, "use16": use16,
                "gb_stock_pk_exp": gb_stock_exp, "gb_stock_pk_pk": gb_stock_pk,
                "gb_r8_tile8": gb_r8_tile8, "gb_r8_tile16": gb_r8_tile16,
                "underfilled_tiles8": underfilled_tiles,
            }
        results[name] = cfg_res
    return results


# --------------------------------------------------------------------------- Section 9: Real L0 Identity-Half Basis Probe
def run_l0_basis_probe(bundle_path: Path, label: str) -> dict:
    """Probe the L0 identity-half basis construction (Plan Section 9) on real trained weights."""
    meta, tens = read_bundle(bundle_path)
    S = int(meta["S"])
    kind = int(meta["L0.kind"])
    J = int(meta["L0.J"])
    C_msg = int(meta["L0.C_msg"])
    pair_sym = int(meta.get("L0.pair_sym", "1"))
    skip_folded = kind in (0, 2)
    print(f"\n================ L0 IDENTITY-HALF BASIS PROBE: {label} ================")
    print(f"Bundle: {bundle_path.name}  S={S} kind={kind} J={J} C_msg={C_msg} skip_folded={skip_folded} pair_sym={pair_sym}")

    # Load first_C0_l and drop zero bias column exactly as src/generic.cu L1145-1156
    Jp_raw = J - 1
    c0_raw = [tens[f"L0.first_C0_{l}"].reshape(S, Jp_raw, -1) for l in range(4)]
    bias_zero = J > 2 and all(np.all(c[:, Jp_raw - 1, :] == 0.0) for c in c0_raw)
    Jp = Jp_raw - 1 if bias_zero else Jp_raw
    c0_s = [c[:, :Jp, :].astype(np.float64) for c in c0_raw]
    print(f"  bias_zero={bias_zero} -> active radial columns Jp={Jp}, output widths={[c.shape[2] for c in c0_s]}")

    # Build ordered-pair C0[l][t, s] of shape [S, S, Jp, lin_cols[l]]
    C0_ord = []
    for l in range(4):
        if skip_folded:
            wsk = tens[f"L0.W_skip_msg_{l}"].astype(np.float64)  # [S, C_msg, C_msg]
            arr = np.einsum("sjc,tcd->tsjd", c0_s[l], wsk)  # [t, s, Jp, C_msg]
        else:
            arr = np.broadcast_to(c0_s[l][None, :, :, :], (S, S, Jp, c0_s[l].shape[2])).copy()
        C0_ord.append(arr)

    # Evaluate real radial functions h(r) on physical domain r in [1.0, 6.0] A (1000 sample radii per pair)
    l0_grid = tens["L0.grid"]
    r0, r1, inv_h = grid_intervals(l0_grid)
    l0_spl = tens["L0.spline"][:, :, :Jp, :].astype(np.float64)  # [Ptab, I, Jp, 4]
    phys_ivs = np.flatnonzero(r1 > 1.0)
    # Sample midpoint t=0.5 of every physical interval
    h_phys_tab = (
        l0_spl[:, phys_ivs, :, 0]
        + 0.5 * l0_spl[:, phys_ivs, :, 1]
        + 0.25 * l0_spl[:, phys_ivs, :, 2]
        + 0.125 * l0_spl[:, phys_ivs, :, 3]
    )  # [Ptab, n_phys, Jp]

    def sym_pair_idx(s: int, t: int) -> int:
        a, b = (s, t) if s < t else (t, s)
        return a * S - (a * (a - 1)) // 2 + (b - a)

    def pair_idx(s: int, t: int) -> int:
        return sym_pair_idx(s, t) if pair_sym == 1 else s * S + t

    # Probe three column-selection strategies for l=3's 64x64 invertible block A1:
    #   (A) unpivoted first Jp columns [:, :Jp]
    #   (B) shared per-receiver-species t QRCP (allows direct identity-sum epilogue across senders s!)
    #   (C) independent per-ordered-pair (t, s) QRCP (best possible conditioning, but requires per-sender scatter!)
    rng = np.random.default_rng(12345)
    strategies = ("unpivoted_0..Jp", "per_receiver_QRCP", "per_pair_QRCP")
    probe_out = {"label": label, "Jp": Jp, "S": S, "C_msg": C_msg, "strategies": {}}

    for strat in strategies:
        kappas = []
        smins = []
        smaxs = []
        fwd_amp_all = []
        bwd_amp_all = []
        table_range_ratio = []
        weight_range_ratio = []
        fp16_ovf_cnt = 0
        per_pair_details = []

        # Precompute per-receiver column pivots if needed
        t_pivots = {}
        if strat == "per_receiver_QRCP":
            for t in range(S):
                # Stack C0_ord[3][t, s] vertically across s: [S*Jp, C_msg]
                M_t = C0_ord[3][t].reshape(S * Jp, -1)
                _, _, piv = scipy_qr(M_t, mode="economic", pivoting=True)
                t_pivots[t] = piv[:Jp]

        for t in range(S):
            for s in range(S):
                A3 = C0_ord[3][t, s]  # [Jp, C_msg]
                if strat == "unpivoted_0..Jp":
                    cols_id = np.arange(Jp)
                elif strat == "per_receiver_QRCP":
                    cols_id = t_pivots[t]
                else:
                    _, _, piv = scipy_qr(A3, mode="economic", pivoting=True)
                    cols_id = piv[:Jp]
                A1 = A3[:, cols_id]  # [Jp, Jp]
                sv = np.linalg.svd(A1, compute_uv=False)
                kappa = float(sv[0] / max(sv[-1], 1e-300))
                kappas.append(kappa)
                smins.append(float(sv[-1]))
                smaxs.append(float(sv[0]))

                # Transform table h -> h_tilde = h @ A1, and C0[l] -> C0_tilde[l] = A1^{-1} @ C0[l]
                pr = pair_idx(s, t)
                H = h_phys_tab[pr]  # [n_phys, Jp]
                H_tilde = H @ A1
                h_ratio = float(np.abs(H_tilde).max() / max(np.abs(H).max(), 1e-30))
                table_range_ratio.append(h_ratio)

                # Test forward & transpose FP32 error amplification across all 4 degrees l=0..3
                worst_f_amp = 0.0
                worst_b_amp = 0.0
                worst_w_ratio = 0.0
                for l in range(4):
                    Cl = C0_ord[l][t, s]  # [Jp, nc]
                    Cl_tilde = np.linalg.solve(A1, Cl)
                    w_ratio = float(np.abs(Cl_tilde).max() / max(np.abs(Cl).max(), 1e-30))
                    worst_w_ratio = max(worst_w_ratio, w_ratio)
                    if np.abs(Cl_tilde).max() > 65504.0 or np.abs(H_tilde).max() > 65504.0:
                        fp16_ovf_cnt += 1

                    # Reference FP64 forward Y = H @ Cl vs stock FP32 vs transformed FP32
                    Y64 = H @ Cl
                    Y32_stock = H.astype(np.float32) @ Cl.astype(np.float32)
                    Y32_tilde = H_tilde.astype(np.float32) @ Cl_tilde.astype(np.float32)
                    # For l==3 identity columns, Y32_tilde[:, cols_id] = H_tilde.astype(np.float32)
                    if l == 3:
                        Y32_tilde[:, cols_id] = H_tilde.astype(np.float32)
                    err_stock = float(np.linalg.norm(Y32_stock.astype(np.float64) - Y64))
                    err_tilde = float(np.linalg.norm(Y32_tilde.astype(np.float64) - Y64))
                    f_amp = err_tilde / max(err_stock, 1e-30)
                    worst_f_amp = max(worst_f_amp, f_amp)

                    # Transpose / backward: G_in [n_phys, nc] -> dH = G @ Cl^T
                    G = rng.standard_normal(Y64.shape)
                    dH64 = G @ Cl.T
                    dH32_stock = G.astype(np.float32) @ Cl.astype(np.float32).T
                    # In transformed basis: dH_tilde = G @ Cl_tilde^T (with identity cols just G[:, cols_id]),
                    # then edge backward contracts dH_tilde with H_tilde'(r) = H'(r) @ A1 -> equivalent to dH_tilde @ A1^T
                    dHt32 = G.astype(np.float32) @ Cl_tilde.astype(np.float32).T
                    if l == 3:
                        # For identity cols, replace the dot contribution with exact G[:, cols_id]
                        rest = np.setdiff1d(np.arange(Cl.shape[1]), cols_id)
                        dHt32 = (
                            G[:, cols_id].astype(np.float32)
                            + G[:, rest].astype(np.float32) @ Cl_tilde[:, rest].astype(np.float32).T
                        )
                    dH32_rec = dHt32 @ A1.astype(np.float32).T
                    berr_stock = float(np.linalg.norm(dH32_stock.astype(np.float64) - dH64))
                    berr_tilde = float(np.linalg.norm(dH32_rec.astype(np.float64) - dH64))
                    b_amp = berr_tilde / max(berr_stock, 1e-30)
                    worst_b_amp = max(worst_b_amp, b_amp)

                fwd_amp_all.append(worst_f_amp)
                bwd_amp_all.append(worst_b_amp)
                weight_range_ratio.append(worst_w_ratio)
                per_pair_details.append({
                    "t": t, "s": s, "kappa": kappa, "smin": float(sv[-1]), "smax": float(sv[0]),
                    "fwd_amp": worst_f_amp, "bwd_amp": worst_b_amp,
                    "h_ratio": h_ratio, "w_ratio": worst_w_ratio,
                })

        print(
            f"  [{strat:18s}] kappa(A1): min={min(kappas):.2f} med={np.median(kappas):.2f} max={max(kappas):.2f} | "
            f"FP32 err amp: fwd max={max(fwd_amp_all):.2f}x, bwd max={max(bwd_amp_all):.2f}x | "
            f"range growth: h={max(table_range_ratio):.2f}x, C0={max(weight_range_ratio):.2f}x | fp16_ovf={fp16_ovf_cnt}"
        )
        probe_out["strategies"][strat] = {
            "kappa_min": float(min(kappas)), "kappa_med": float(np.median(kappas)), "kappa_max": float(max(kappas)),
            "fwd_amp_max": float(max(fwd_amp_all)), "bwd_amp_max": float(max(bwd_amp_all)),
            "h_range_max": float(max(table_range_ratio)), "w_range_max": float(max(weight_range_ratio)),
            "fp16_ovf_cnt": fp16_ovf_cnt, "pairs": per_pair_details,
        }

    # Check L0.spline table duplication & MAC arithmetic
    sym_tables = S * (S + 1) // 2 if pair_sym == 1 else S * S
    ord_tables = S * S
    l0_table_mb = l0_spl.nbytes / 1e6
    mac_saved_per_atom = 7 * S * Jp * Jp
    mac_total_c0 = 16 * S * Jp * C_msg
    print(f"  Table duplication: {sym_tables} -> {ord_tables} tables ({ord_tables/sym_tables:.2f}x, "
          f"{l0_table_mb:.2f} -> {l0_table_mb * ord_tables / sym_tables:.2f} MB) | "
          f"MACs saved/atom/dir: {mac_saved_per_atom:,} / {mac_total_c0:,} ({100*mac_saved_per_atom/mac_total_c0:.2f}% of L0 C0 GEMMs)")
    probe_out["table_dup_factor"] = ord_tables / sym_tables
    probe_out["mac_saved_per_atom_dir"] = mac_saved_per_atom
    probe_out["mac_total_c0_per_atom_dir"] = mac_total_c0
    return probe_out


# --------------------------------------------------------------------------- Bonus: Order 5 Static L1 Channel-Map Gram Bound
def run_l1_channel_gram_probe(bundle_path: Path, label: str) -> dict:
    """Static transfer-map Gram bound G_a = U_a [sum_p (V_p V_p^T) * (R_p^T R_p)] U_a^T (r >= 1.0 A, lam=0.1 A)."""
    meta, tens = read_bundle(bundle_path)
    Cx = int(meta["L1.C_x"])
    lx = int(meta["L1.lmax_x"])
    n_paths = int(meta["L1.n_paths"])
    paths = conv_paths(lx)
    Q = n_paths * Cx
    r0, r1, inv_h = grid_intervals(tens["L1.grid"])
    raw_t = tens["L1.spline"][:, :, :Q, :].astype(np.float64)  # [Ptab, I, Q, 4]
    phys = np.flatnonzero(r1 > 1.0)
    h_w = 1.0 / inv_h[phys]

    # Exact 4-pt Gauss-Legendre integration of cubic products on r >= 1.0 A
    gl_x, gl_w = np.polynomial.legendre.leggauss(4)
    tq = 0.5 * (gl_x + 1.0)
    wq = 0.5 * gl_w
    B_val = np.stack([np.ones_like(tq), tq, tq ** 2, tq ** 3], axis=-1)
    B_drv = np.stack([np.zeros_like(tq), np.ones_like(tq), 2 * tq, 3 * tq ** 2], axis=-1)
    lam = 0.1

    # Slot offsets per output degree l3
    count = [0, 0, 0, 0]
    slots = []
    for _, _, l3 in paths:
        slots.append((l3, count[l3]))
        count[l3] += 1

    print(f"\n================ ORDER 5 STATIC L1 CHANNEL-MAP GRAM BOUND: {label} ================")
    out = {"label": label, "degrees": {}}
    for a in range(lx + 1):
        U = tens[f"L1.W_up_{a}"].astype(np.float64)  # [C_in, Cx]
        M_acc = np.zeros((Cx, Cx), dtype=np.float64)
        for k, (l1, l2, l3) in enumerate(paths):
            if l1 != a:
                continue
            _, j = slots[k]
            Wlin = tens[f"L1.W_lin_{l3}"].astype(np.float64)  # [n_l3 * Cx, lin_cols]
            Vp = Wlin[j * Cx : (j + 1) * Cx, :]  # [Cx, lin_cols]
            VVt = Vp @ Vp.T  # [Cx, Cx]
            # R_p^T R_p over all pairs and physical intervals (value + lam * d/dr)
            c_k = raw_t[:, phys, k * Cx : (k + 1) * Cx, :]  # [Ptab, n_phys, Cx, 4]
            W_q = np.einsum("pick,mk->pim c".replace(" ", ""), c_k, B_val)  # [P, I, m, Cx]
            dW_q = np.einsum("pick,mk->pimc", c_k, B_drv) * inv_h[phys][None, :, None, None]
            wt = (h_w[:, None] * wq[None, :])[None, :, :, None]  # [1, I, m, 1]
            RRt = np.einsum("pimc,pimd->cd", wt * W_q, W_q) + (lam ** 2) * np.einsum("pimc,pimd->cd", wt * dW_q, dW_q)
            M_acc += VVt * RRt
        G = U @ M_acc @ U.T
        G = 0.5 * (G + G.T)
        eigs = np.linalg.eigvalsh(G)[::-1]
        eigs = np.maximum(eigs, 0.0)
        tr = float(eigs.sum())
        bounds = {}
        for k_keep in (32, 48, 64, 96, 112):
            if k_keep < len(eigs):
                bounds[k_keep] = float(math.sqrt(float(eigs[k_keep:].sum()) / max(tr, 1e-300)))
        print(f"  sender degree a={a} (C_in={U.shape[0]} -> Cx={Cx}): "
              + "  ".join(f"k={k}:>={100*v:.2f}%" for k, v in bounds.items()))
        out["degrees"][str(a)] = {"C_in": int(U.shape[0]), "Cx": Cx, "rel_err_lower_bounds": bounds}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundles", nargs="*", help="Paths to .loup bundles to screen")
    ap.add_argument("--windows", type=float, nargs="+", default=[5.5, 5.0, 4.5], help="Outer shell start radii (A)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 6, 8, 10, 12, 16], help="Shared basis ranks")
    ap.add_argument("--no-tile-fill", action="store_true", help="Skip SrTiO3 periodic tile-fill screen")
    ap.add_argument("--json-out", type=Path, default=None, help="Save structured JSON results")
    args = ap.parse_args()

    results = {"order3": [], "l0_basis": [], "order5_gram": []}
    for b in args.bundles:
        bp = Path(b)
        label = bp.stem
        results["order3"].append(run_order3_screen(bp, label, args.windows, args.ranks))
        results["l0_basis"].append(run_l0_basis_probe(bp, label))
        results["order5_gram"].append(run_l1_channel_gram_probe(bp, label))

    if not args.no_tile_fill:
        results["srtio3_tile_fill"] = srtio3_tile_fill_screen([5.5, 5.25, 5.0, 4.5])

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"\nWrote JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
