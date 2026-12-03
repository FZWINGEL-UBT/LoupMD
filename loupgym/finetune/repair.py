"""Find and zero the layer-0 radial-bias weights that make a fine-tuned bundle's energy step at the cutoff.

A generic bundle's layer 0 folds the radial chain's columns into ``L0.first_C0_l`` (rows ``s * Jp + j``, species
``s``). Column ``Jp - 1`` is the chain's constant column: the bias of MACE's radial MLP, which MACE does not have,
so every export writes zero rows for it. The column is 1 at every distance, including ``r_max``: nonzero weights on it
add an energy term that counts the neighbours inside the cutoff, which jumps when a pair crosses ``r_max``. Forces
cannot see the jump, so NVE runs heat up at a rate that does not depend on the timestep. ``loupgym finetune`` before
0.0.5 trained those rows; :func:`repair` sets them back to zero and leaves every other byte of the file as it was.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from loupmd.errors import InputError

_MAGIC, _END = b"LOUPC001", b"LOUPEND\0"
_DTYPES = {0: np.float32, 1: np.float64, 2: np.int32, 3: np.uint8}


def _entries(data):
    """{name: (dtype, shape, byte offset)} of a LOUPC001 file's bytes."""
    if data[:8] != _MAGIC or data[-8:] != _END:
        raise InputError("not a LOUPC001 .loup bundle")
    (n,) = struct.unpack_from("<I", data, 8)
    o, out = 12, {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<H", data, o)
        o += 2
        name = bytes(data[o:o + ln]).decode()
        o += ln
        code, nd = data[o], data[o + 1]
        o += 2
        shape = struct.unpack_from(f"<{nd}Q", data, o)
        o += 8 * nd
        dt = np.dtype(_DTYPES[code])
        out[name] = (dt, tuple(int(d) for d in shape), o)
        o += int(np.prod(shape, dtype=np.int64)) * dt.itemsize if nd else dt.itemsize
    return out


def _array(data, entry):
    dt, shape, off = entry
    return np.frombuffer(data, dt, int(np.prod(shape, dtype=np.int64)) if shape else 1, off).reshape(shape)


def _meta(data, ents):
    text = bytes(_array(data, ents["meta"])).decode()
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def _bias_rows(data, ents):
    """[(entry name, row indices)] of the layer-0 bias rows, or [] when layer 0 has no folded radial table."""
    meta = _meta(data, ents)
    if meta.get("L0.first_hidden", "0") != "1":
        return []
    S = int(meta["S"])
    rows = []
    for l in range(4):
        name = f"L0.first_C0_{l}"
        nrows = ents[name][1][0]
        jp = nrows // S
        rows.append((name, [s * jp + jp - 1 for s in range(S)]))
    return rows


def cutoff_bias(path) -> dict:
    """``{"bias_max": largest |weight| on the bias rows, "column_at_rmax": the bias column's largest |value| at r_max,
    "discontinuous": whether the energy steps at the cutoff}`` of a bundle."""
    if not Path(path).is_file():
        raise InputError(f"{path}: no such file")
    data = Path(path).read_bytes()
    ents = _entries(data)
    rows = _bias_rows(data, ents)
    if not rows:
        return {"bias_max": 0.0, "column_at_rmax": 0.0, "discontinuous": False}
    bias = max(float(np.abs(_array(data, ents[name])[idx]).max()) for name, idx in rows)
    spline = _array(data, ents["L0.spline"]).astype(np.float64)  # [P, intervals, Q1, 4]
    at_rmax = float(np.abs(spline[:, -1, -2, :].sum(-1)).max())
    return {"bias_max": bias, "column_at_rmax": at_rmax, "discontinuous": bias > 0.0 and at_rmax > 1e-6}


def repair(path, output) -> dict:
    """Write ``output``: ``path`` with the layer-0 bias rows zeroed (atomically). Returns :func:`cutoff_bias` of the
    input plus ``"output"``."""
    src, dst = Path(path), Path(output)
    if src.resolve() == dst.resolve():
        raise InputError("repair writes a new file: give an output path other than the input")
    report = cutoff_bias(src)
    data = bytearray(src.read_bytes())
    ents = _entries(data)
    for name, idx in _bias_rows(data, ents):
        dt, (nrows, ncols), off = ents[name]
        for r in idx:
            start = off + r * ncols * dt.itemsize
            data[start:start + ncols * dt.itemsize] = bytes(ncols * dt.itemsize)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(bytes(data))
    os.replace(tmp, dst)
    return {**report, "output": str(dst)}
