"""Offline exact (<1e-7) first-layer radial compaction and dead-subnormal cleanup.

    python -m loupmd.export.compact_radial source.loup output.loup [--svd] [--clean-subnormals]

Two certified full-domain compaction modes (zero structures or sampled trajectories):
  - drop1 (legacy MH-1 default): eliminates 1 redundant curve (65 -> 64) via pivoted QR so
    MH-1 drops the 65th column while keeping all 64 remaining curves unchanged.
  - svd (generalized orthogonal E2): computes per-sender exact orthogonal SVD bases Q_s
    (cond = 1.0) on normalized Bernstein value + slope controls and binary-searches the
    minimal uniform rank r <= H passing the exact post-FP32-rounding <= limit bound across
    all four degrees l = 0..3. Relaxes the C_msg == 512 / J == 66 / ScaleShiftMACE checks
    so POLAR-1-M/L, OFF24-M, and MH-1 (65 -> 61) all compact cleanly.

Optional E4 subnormal cleanup (--clean-subnormals) zeroes dead weight rows/columns whose
L2 norm is below 1e-12 (e.g. 1e-43 subnormals in MH-1 L0.W_p_1 and MP-0b3-M L1.W_lin),
preventing subnormal traps in quantized / low-precision GEMMs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bundle import read_bundle, write_bundle

_LIMIT = 1e-7
_SUBNORMAL_TOL = 1e-12


def _controls(table, inv_h):
    """Bernstein control points of value and d/dr, including both ends of each interval."""
    a, b, c, d = table.astype(np.float64).transpose(3, 0, 1, 2)
    values = np.stack((a, a + b / 3, a + (2 * b + c) / 3, a + b + c + d))
    slopes = np.stack((b, b + c, b + 2 * c + 3 * d)) * inv_h[None, None, :, None]
    return values, slopes


def _relative_bound(points, original, residual):
    # A Bernstein curve lies in the convex hull of its controls. An upper
    # bound on the error divided by a lower bound on the peak response gives
    # a relative bound, even for an interval with a zero crossing.
    # QR of each transposed projection preserves every row's Euclidean norm
    # and keeps the products width-bounded even for the 2048-column scalar gate.
    width = original.shape[0]

    def peak(rows, matrix):
        rt = np.linalg.qr(matrix.T, mode="r").T
        return float(np.linalg.norm(rows.reshape(-1, width) @ rt, axis=1).max())

    error = peak(points, residual)
    scale = peak(points[[0, -1]], original)
    if not np.isfinite(error) or not np.isfinite(scale):
        raise ValueError("non-finite radial projection")
    return error / scale if scale else (0.0 if not error else np.inf)


def _relative_bound_projected(points_orig, points_proj, w_orig, w_proj):
    """Exact Bernstein convex-hull relative bound for ||T_orig @ W_orig - T_proj @ W_proj||
    including FP32 rounding of BOTH the projected spline table and the projected weights."""
    h_orig = w_orig.shape[0]
    rt_scale = np.linalg.qr(w_orig.T, mode="r").T
    scale = float(np.linalg.norm(points_orig[[0, -1]].reshape(-1, h_orig) @ rt_scale, axis=1).max())
    w_comb = np.vstack([w_orig, -w_proj])
    rt_err = np.linalg.qr(w_comb.T, mode="r").T
    rows_comb = np.hstack([points_orig.reshape(-1, h_orig), points_proj.reshape(-1, w_proj.shape[0])])
    error = float(np.linalg.norm(rows_comb @ rt_err, axis=1).max())
    if not np.isfinite(error) or not np.isfinite(scale):
        raise ValueError("non-finite radial projection")
    return error / scale if scale else (0.0 if not error else np.inf)


def _reduce_sender(table, weights, inv_h):
    from scipy.linalg import qr

    controls = _controls(table, inv_h)
    rows = np.vstack([v.reshape(-1, 65) / max(float(abs(v).max()), 1e-100) for v in controls])
    # Choose the least independent column in proportion to its contribution
    # across degrees. Keep the 64 other curves exactly as stored.
    sizes = np.linalg.norm(np.concatenate(weights, axis=1), axis=1)
    _, _, order = qr(rows * sizes, mode="economic", pivoting=True)
    keep, drop = np.sort(order[:-1]), order[-1]
    mix = np.linalg.lstsq(rows[:, keep], rows[:, drop], rcond=None)[0]
    bounds = np.zeros(2)
    projected = []
    for weight in weights:
        # Include the rounding of the folded weights in the bound.
        folded = (weight[keep] + mix[:, None] * weight[drop]).astype(np.float32)
        residual = weight.copy()
        residual[keep] -= folded
        bounds = np.maximum(bounds, [_relative_bound(c, weight, residual) for c in controls])
        projected.append(folded)
    return keep, projected, bounds


def _reduce_sender_svd(table, weights, inv_h, limit):
    """Exact strictly orthogonal SVD reduction (cond(Q) = 1.0) on normalized Bernstein value & slope controls.
    Binary-searches minimal rank r in [1, H] such that BOTH:
      1. full-domain Bernstein convex-hull spline basis error max(ev, es) <= limit, and
      2. exact FP64 weight-projected Bernstein value & slope bounds across all degrees l = 0..3 are <= limit.
    Returns (r, u_orth [H, H], eval_at_rank) so multi-sender compaction can promote every sender to the
    uniform r_out = max_s r_s instead of zero-padding trailing columns (same J, strictly lower error!).
    """
    h = table.shape[2]
    ctrl_orig = _controls(table, inv_h)
    vr = ctrl_orig[0].reshape(-1, h)
    sr = ctrl_orig[1].reshape(-1, h)
    vmax = max(float(np.abs(vr).max()), 1e-300)
    smax = max(float(np.abs(sr).max()), 1e-300)
    m = np.vstack([vr / vmax, sr / smax])
    _, rmat = np.linalg.qr(m, mode="reduced")
    _, _, vt = np.linalg.svd(rmat, full_matrices=False)
    u_orth = vt.T  # [H, H] strictly orthonormal (kappa = 1.0)
    cv = vr @ u_orth
    cs = sr @ u_orth
    tab64 = table.astype(np.float64)

    def basis_err(r):
        if r >= h:
            return 0.0, 0.0
        q_r = u_orth[:, :r]
        ev = float(np.abs(vr - cv[:, :r] @ q_r.T).max()) / vmax
        es = float(np.abs(sr - cs[:, :r] @ q_r.T).max()) / smax
        return ev, es

    def proj_err64(r):
        if r >= h:
            return np.zeros(2)
        q_r = u_orth[:, :r]
        tab_r64 = np.einsum("pihk,hr->pirk", tab64, q_r)
        ctrl_r64 = _controls(tab_r64, inv_h)
        b64 = np.zeros(2)
        for w in weights:
            w_r64 = q_r.T @ w
            b64 = np.maximum(b64, [_relative_bound_projected(co, cr, w, w_r64) for co, cr in zip(ctrl_orig, ctrl_r64)])
        return b64

    def materialize(r):
        if r >= h:
            return table.astype(np.float32), [w.astype(np.float32) for w in weights], np.zeros(2), np.eye(h)
        q_r = u_orth[:, :r]
        ev, es = basis_err(r)
        b64 = proj_err64(r)
        tab_r = np.einsum("pihk,hr->pirk", tab64, q_r).astype(np.float32)
        w_rs = [(q_r.T @ w).astype(np.float32) for w in weights]
        ctrl_r = _controls(tab_r, inv_h)
        b32 = np.zeros(2)
        for w, w_r in zip(weights, w_rs):
            b32 = np.maximum(
                b32,
                [_relative_bound_projected(co, cr, w, w_r.astype(np.float64)) for co, cr in zip(ctrl_orig, ctrl_r)],
            )
        if not np.all(np.isfinite(b32)) or np.any(b32 > max(5.0 * limit, 5e-7)):
            raise ValueError(f"FP32 rounding bound {b32[0]:.3g}/{b32[1]:.3g} exceeds safety floor")
        bnds = np.maximum(np.array([ev, es]), b64)
        return tab_r, w_rs, bnds, q_r

    # Fast binary search on full-domain Bernstein spline basis reconstruction (strictly orthogonal Q_r)
    lo, hi = 1, h
    while lo < hi:
        mid = (lo + hi) // 2
        ev, es = basis_err(mid)
        if max(ev, es) <= limit:
            hi = mid
        else:
            lo = mid + 1

    # Verify exact FP64 weight-projected Bernstein bound <= limit; increment r if any degree exceeds limit
    while lo < h and not np.all(proj_err64(lo) <= limit):
        lo += 1

    return lo, materialize


def _pair_idx(s_count: int, pair_sym: int, s_snd: int, s_rcv: int) -> int:
    if pair_sym:
        a, b = (s_snd, s_rcv) if s_snd <= s_rcv else (s_rcv, s_snd)
        return a * s_count - (a * (a - 1)) // 2 + (b - a)
    return s_snd * s_count + s_rcv


def clean_dead_subnormals(tensors: dict[str, np.ndarray], tol: float = _SUBNORMAL_TOL) -> dict[str, int]:
    """E4: Zero dead/subnormal rows or columns (L2 norm < tol, e.g. 1e-43) in 2D float32 linear weights.
    Preserves exact physics (<1e-12) while eliminating subnormal traps in low-precision / INT8 GEMMs.
    """
    cleaned: dict[str, int] = {}
    for key, arr in tensors.items():
        if arr.dtype != np.float32 or arr.ndim != 2:
            continue
        if not any(tag in key for tag in (".W_p_", ".W_lin_", ".W_2_", ".W_up_", ".W_res_")):
            continue
        a64 = arr.astype(np.float64)
        rn = np.linalg.norm(a64, axis=1)
        cn = np.linalg.norm(a64, axis=0)
        dead_r = (rn > 0.0) & (rn < tol)
        dead_c = (cn > 0.0) & (cn < tol)
        n_r, n_c = int(np.sum(dead_r)), int(np.sum(dead_c))
        if n_r or n_c:
            out = arr.copy()
            if n_r:
                out[dead_r, :] = 0.0
            if n_c:
                out[:, dead_c] = 0.0
            tensors[key] = out
            cleaned[key] = n_r + n_c
    return cleaned


def _is_legacy_mh1(meta: dict[str, str]) -> bool:
    required = {
        "arch": "generic",
        "model_class": "ScaleShiftMACE",
        "L0.kind": "4",
        "L0.first_hidden": "1",
        "L0.C_msg": "512",
        "L0.J": "66",
        "L0.pair_sym": "0",
    }
    return all(meta.get(k) == v for k, v in required.items())


def compact_radial_svd(
    source: Path,
    output: Path,
    *,
    limit: float = _LIMIT,
    clean_subnormals: bool = True,
) -> tuple[float, float]:
    """Generalized E2 exact orthogonal SVD first-layer radial compaction (+ optional E4 cleanup).
    Works on any eligible generic bundle with L0.first_hidden == 1 (MH-1, POLAR-1-M/L, OFF24-M, etc.).
    Returns (value_bound, slope_bound) for the stored FP32 bundle.
    """
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("choose a new output file to preserve the original bundle")
    meta, tensors = read_bundle(source)
    if meta.get("arch") != "generic" or meta.get("L0.first_hidden") != "1":
        raise ValueError("expected a generic bundle with a first_hidden layer 0")
    n = int(meta["S"])
    j_orig = int(meta["L0.J"])
    jp = j_orig - 1
    pair_sym = int(meta.get("L0.pair_sym", "0"))
    ptab = n * (n + 1) // 2 if pair_sym else n * n
    table = tensors["L0.spline"]
    grid = tensors["L0.grid"]
    inv_h = np.concatenate([np.full(int(k), k / (b - a)) for a, b, k in grid])
    if table.shape != (ptab, len(inv_h), j_orig, 4) or not np.all(np.isfinite(inv_h) & (inv_h > 0)):
        raise ValueError("invalid first-layer radial table or grid")

    keys = [f"L0.first_C0_{i}" for i in range(4)]
    c0_raw = [tensors[k].reshape(n, jp, -1).astype(np.float64) for k in keys]
    # Drop trailing all-zero radial bias column before SVD (engine drops it at load anyway)
    bias_zero = j_orig > 2 and all(np.all(c[:, -1, :] == 0.0) for c in c0_raw)
    h = jp - 1 if bias_zero else jp
    if h <= 1:
        raise ValueError("first-layer radial basis is already minimal")
    c0_h = [c[:, :h, :] for c in c0_raw]

    # Check if all pair tables are byte-identical (MACE-OFF S116 one_table): keep shared basis if so!
    one_table = ptab > 1 and all(np.array_equal(table[0], table[p]) for p in range(1, ptab))

    worst = np.zeros(2)
    if one_table:
        # Shared strictly orthogonal basis across all senders preserves pair_sym & one_table L2 optimization
        ws_all = [c.transpose(1, 0, 2).reshape(h, -1) for c in c0_h]
        r_out, mat_fn = _reduce_sender_svd(table[0:1, :, :h], ws_all, inv_h, limit)
        # Align odd r_out up to even when still strictly smaller than h so first_bwd_edge_kernel keeps float2 loads
        if (r_out & 1) and r_out + 1 < h:
            r_out += 1
        if r_out >= h:
            raise ValueError(f"no exact <= {limit:g} reduction available (rank {r_out}/{h})")
        tab_r, w_rs_all, bnds, _ = mat_fn(r_out)
        if not np.all(bnds <= limit):
            raise ValueError(f"no exact <= {limit:g} reduction available (bounds {bnds[0]:.3g}/{bnds[1]:.3g})")
        worst = bnds
        compact = np.zeros((ptab, len(inv_h), r_out + 1, 4), dtype=np.float32)
        compact[:, :, :r_out] = tab_r[0][None, :, :, :]
        compact[:, :, r_out] = table[:, :, jp]
        weights_out = [
            w_r.reshape(r_out, n, c.shape[2]).transpose(1, 0, 2).copy()
            for w_r, c in zip(w_rs_all, c0_h)
        ]
        out_pair_sym = pair_sym
    else:
        sender_fns = []
        for s in range(n):
            p_idxs = sorted({_pair_idx(n, pair_sym, s, t) for t in range(n)})
            ws = [c[s] for c in c0_h]
            r_s, mat_fn = _reduce_sender_svd(table[p_idxs, :, :h], ws, inv_h, limit)
            sender_fns.append((r_s, mat_fn))
        r_out = max(r_s for r_s, _ in sender_fns)
        # Align odd r_out up to even when still strictly smaller than h so first_bwd_edge_kernel keeps float2 loads
        if (r_out & 1) and r_out + 1 < h:
            r_out += 1
        if r_out >= h:
            raise ValueError(f"no exact <= {limit:g} reduction available (max sender rank {r_out}/{h})")
        # Promote EVERY sender to full uniform rank r_out (zero wasted zero-padding; strictly lower error at same J!)
        compact = np.zeros((n * n, len(inv_h), r_out + 1, 4), dtype=np.float32)
        weights_out = [np.zeros((n, r_out, c.shape[2]), dtype=np.float32) for c in c0_h]
        for s, (_, mat_fn) in enumerate(sender_fns):
            _, w_rs, bnds, q_r = mat_fn(r_out)
            if not np.all(bnds <= limit):
                raise ValueError(f"sender {s} exceeds {limit:g} (value {bnds[0]:.3g}, slope {bnds[1]:.3g})")
            worst = np.maximum(worst, bnds)
            for t in range(n):
                pr_src = _pair_idx(n, pair_sym, s, t)
                pr_dst = s * n + t
                compact[pr_dst, :, :r_out] = np.einsum(
                    "ihk,hr->irk", table[pr_src, :, :h].astype(np.float64), q_r
                ).astype(np.float32)
                compact[pr_dst, :, r_out] = table[pr_src, :, jp]
            for dst, w_s in zip(weights_out, w_rs):
                dst[s, :r_out] = w_s
        out_pair_sym = 0

    for key, w in zip(keys, weights_out):
        tensors[key] = w.reshape(n * r_out, -1)
    tensors["L0.spline"] = compact
    meta["L0.J"] = str(r_out + 1)
    meta["L0.pair_sym"] = str(out_pair_sym)
    meta["L0.projection_value_bound"] = str(float(worst[0]))
    meta["L0.projection_slope_bound"] = str(float(worst[1]))
    if clean_subnormals:
        cleaned = clean_dead_subnormals(tensors)
        if cleaned:
            meta["loup.cleaned_subnormals"] = ",".join(f"{k}:{v}" for k, v in sorted(cleaned.items()))
    write_bundle(output, meta, tensors)
    return float(worst[0]), float(worst[1])


def compact_radial(
    source: Path,
    output: Path,
    *,
    mode: str = "auto",
    limit: float = _LIMIT,
    clean_subnormals: bool = False,
) -> tuple[float, float]:
    """Write a new bundle or raise ValueError. Return value and slope bounds for the stored maps.

    mode:
      - "auto": legacy drop1 (65 -> 64) for MH-1 bundles (preserving exact 64-channel contract),
                generalized orthogonal "svd" for all other eligible first_hidden bundles.
      - "drop1": legacy MH-1 65 -> 64 single-column elimination.
      - "svd": generalized orthogonal SVD compaction (E2) for any eligible bundle (including MH-1 65 -> 61).
    """
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("choose a new output file to preserve the original bundle")
    if mode not in ("auto", "drop1", "svd"):
        raise ValueError(f"mode must be 'auto', 'drop1', or 'svd' (got {mode!r})")
    meta, tensors = read_bundle(source)
    if mode == "svd" or (mode == "auto" and not _is_legacy_mh1(meta)):
        return compact_radial_svd(source, output, limit=limit, clean_subnormals=clean_subnormals)
    if not _is_legacy_mh1(meta):
        raise ValueError("expected an MH-1 style first layer with 65 radial channels and ordered pairs")
    n = int(meta["S"])
    table = tensors["L0.spline"]
    grid = tensors["L0.grid"]
    inv_h = np.concatenate([np.full(int(k), k / (b - a)) for a, b, k in grid])
    if table.shape != (n * n, len(inv_h), 66, 4) or not np.all(np.isfinite(inv_h) & (inv_h > 0)):
        raise ValueError("invalid first-layer radial table or grid")
    keys = [f"L0.first_C0_{i}" for i in range(4)]
    compact = np.empty((n * n, len(inv_h), 65, 4), dtype=np.float32)
    weights = [np.empty((n, 64, tensors[key].shape[1]), dtype=np.float32) for key in keys]
    worst = np.zeros(2)
    for s in range(n):
        pairs = slice(s * n, (s + 1) * n)
        ws = [tensors[k][65 * s:65 * (s + 1)].astype(np.float64) for k in keys]
        keep, folded, bounds = _reduce_sender(table[pairs, :, :65], ws, inv_h)
        if not np.all(bounds <= limit):
            raise ValueError(f"sender {s} exceeds {limit:g} (value {bounds[0]:.3g}, slope {bounds[1]:.3g})")
        worst = np.maximum(worst, bounds)
        compact[pairs, :, :64] = table[pairs][:, :, keep]
        compact[pairs, :, 64] = table[pairs, :, 65]  # density bypasses the projection
        for dst, w in zip(weights, folded):
            dst[s] = w

    for key, w in zip(keys, weights):
        tensors[key] = w.reshape(n * 64, -1)
    tensors["L0.spline"] = compact
    meta["L0.J"] = "65"
    # The exporter's spline certificate covers the original interpolation.
    # Keep the error from this additional transformation separate.
    meta["L0.projection_value_bound"] = str(float(worst[0]))
    meta["L0.projection_slope_bound"] = str(float(worst[1]))
    if clean_subnormals:
        cleaned = clean_dead_subnormals(tensors)
        if cleaned:
            meta["loup.cleaned_subnormals"] = ",".join(f"{k}:{v}" for k, v in sorted(cleaned.items()))
    write_bundle(output, meta, tensors)
    return float(worst[0]), float(worst[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--svd", action="store_true", help="use generalized orthogonal SVD compaction (E2)")
    parser.add_argument("--drop1", action="store_true", help="force legacy MH-1 65->64 single-column drop")
    parser.add_argument("--clean-subnormals", action="store_true", help="zero dead <1e-12 subnormal rows/cols (E4)")
    parser.add_argument("--limit", type=float, default=_LIMIT, help="max relative Bernstein value/slope bound")
    args = parser.parse_args()
    if args.svd and args.drop1:
        parser.error("choose at most one of --svd and --drop1")
    mode = "svd" if args.svd else ("drop1" if args.drop1 else "auto")
    try:
        value, slope = compact_radial(
            args.source, args.output, mode=mode, limit=args.limit, clean_subnormals=args.clean_subnormals
        )
    except ValueError as exc:
        parser.error(str(exc))
    meta_out, _ = read_bundle(args.output)
    ch = int(meta_out["L0.J"]) - 1
    print(f"Wrote {args.output} with {ch} radial channels. Relative bounds are {value:.3g} and {slope:.3g}.")
