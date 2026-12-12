"""Make a separate 64-channel first-layer bundle for an eligible MH-1 model.

    python -m loupmd.export.compact_radial source.loup output.loup

A 65th column makes the engine use a wider padded projection and handle one
extra column in the edge backward. Eliminate a redundant curve only when all
four projected messages and their radial derivatives pass a full-domain test.
No structures or sampled trajectory distances enter the fit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bundle import read_bundle, write_bundle

_LIMIT = 1e-7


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
    # and keeps the products 65 wide even for the 2048-column scalar gate.
    def peak(rows, matrix):
        rt = np.linalg.qr(matrix.T, mode="r").T
        return float(np.linalg.norm(rows.reshape(-1, 65) @ rt, axis=1).max())

    error = peak(points, residual)
    scale = peak(points[[0, -1]], original)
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


def compact_radial(source: Path, output: Path) -> tuple[float, float]:
    """Write a new bundle or raise ValueError. Return value and slope bounds for the stored maps."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("choose a new output file to preserve the original bundle")
    meta, tensors = read_bundle(source)
    required = {"arch": "generic", "model_class": "ScaleShiftMACE", "L0.kind": "4", "L0.first_hidden": "1",
                "L0.C_msg": "512", "L0.J": "66", "L0.pair_sym": "0"}
    if any(meta.get(k) != v for k, v in required.items()):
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
        if not np.all(bounds <= _LIMIT):
            raise ValueError(f"sender {s} exceeds {_LIMIT:g} (value {bounds[0]:.3g}, slope {bounds[1]:.3g})")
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
    write_bundle(output, meta, tensors)
    return float(worst[0]), float(worst[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        value, slope = compact_radial(args.source, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output} with 64 radial channels. Relative bounds are {value:.3g} and {slope:.3g}.")
