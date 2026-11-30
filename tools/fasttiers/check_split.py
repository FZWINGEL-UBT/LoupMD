"""Correctness of the fast-tier bundles against the float64 PyTorch student (plans/fast-tiers.md).

For a student (``.pt`` + its ``.loup``): the one-layer subset bundle (``F``) and the LR-scaled bundles (``x0``, ``x3``)
through the engine, against the PyTorch student with E_LR zeroed and against ``E_site + m * E_LR``. Also a randomly
initialised one-layer student (c0 = c1 = c2 = 0, no pol_field, r_max2 0.5 A), saved as the trainer saves it, converted
and exported. One JSON line per frame and bundle.

usage: check_split.py OUTDIR FRAMES.xyz NAME=student.pt[:student.loup][@frames.xyz] ...
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ftools  # noqa: E402


def torch_ef(m, at):
    import torch
    from loupgym.distill.fast_lrsk import batch_graph_items, build_graph_items
    items, _, _ = build_graph_items([at], m.zs, float(max(m.r_max, m.r_max2)))
    dev = next(m.parameters()).device
    b = batch_graph_items(items, device=dev, dtype=torch.float64)
    out = m(b, training=False, compute_force=True, compute_stress=False)
    return float(out["energy"][0].item()), out["forces"].detach().double().cpu().numpy()


def eng_ef(path, at):
    import os
    if os.environ.get("NO_ENGINE") == "1":
        return float("nan"), np.full((len(at), 3), np.nan)
    from loupmd import LoupEngine
    eng = LoupEngine(str(path))
    eng.set_system(at.numbers.astype(np.int32), at.get_masses(), skin=0.5)
    e, f, _ = eng.evaluate(np.ascontiguousarray(at.positions, dtype=np.float64),
                           np.ascontiguousarray(at.cell.array, dtype=np.float64), compute_stress=False)
    del eng
    return float(e), np.asarray(f)


def cmp(tag, frame, at, e_ref, f_ref, e, f):
    r = {"tag": tag, "frame": frame, "N": len(at), "dE_meV_at": abs(e - e_ref) * 1e3 / len(at),
         "dF_max": float(np.abs(f - f_ref).max()), "F_rms": float(np.sqrt(np.mean(f_ref ** 2)))}
    print(json.dumps(r), flush=True)
    return r


def random_one_layer(outdir, frames):
    import torch
    from loupgym.distill.fast_lrsk import FastLRSKStudent, build_graph_items, save_student_checkpoint
    zs = sorted(set(int(z) for at in frames for z in at.numbers))
    torch.manual_seed(3)
    torch.set_default_dtype(torch.float64)
    m = FastLRSKStudent(zs=zs, r_max=4.5, r_max2=0.5, lmax=2, lfeat=2, taper=[16, 16, 16], n_base=8, n_base2=8,
                        c0=0, c1=0, c2=0, readout_width=64, readout_depth=1, radial_warp=2.0, pol_field=False,
                        sym=True, energy_scale=0.8, z_c=2.0)
    torch.set_default_dtype(torch.float32)
    items, _, _ = build_graph_items(frames[:4], zs, 4.5)
    m.calibrate_buffers(items, bs=4)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    pt = outdir / "rand1L_lrsk.pt"
    save_student_checkpoint(m, pt, extra_args={"lrsk": True})
    ck = torch.load(str(pt), weights_only=False)
    ck["energy_scale"] = 0.8
    torch.save(ck, str(pt))
    return pt


def main():
    import torch
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frames = read(sys.argv[2], ":2")
    import os
    dev = os.environ.get("DEV", "cuda")
    rows = []
    specs = []
    for spec in sys.argv[3:]:
        name, files = spec.split("=", 1)
        files, _, fr = files.partition("@")
        pt, _, loup = files.partition(":")
        specs.append((name, Path(pt), Path(loup) if loup else None, fr or sys.argv[2]))
    # random one-layer student, as the trainer would save it
    specs.append(("rand1L", random_one_layer(out, read(sys.argv[2], ":4")), None, sys.argv[2]))
    for name, pt, loup, fr in specs:
        frames = read(fr, ":2")
        m_full = ftools.load_student(pt, device=dev)
        m_site = ftools.site_only(copy.deepcopy(m_full))
        f_loup = out / f"{name}_F.loup"
        ftools.to_one_layer(pt, out / f"{name}_F.pt", f_loup)
        m_1l = ftools.load_student(out / f"{name}_F.pt", device=dev)
        lr = loup is not None
        if lr:
            ftools.scale_lr_bundle(loup, out / f"{name}_x0.loup", 0.0)
            ftools.scale_lr_bundle(loup, out / f"{name}_x3.loup", 3.0)
        for i, at in enumerate(frames):
            ef, ff = torch_ef(m_full, at)
            es, fs = torch_ef(m_site, at)
            e1, f1 = torch_ef(m_1l, at)
            rows.append(cmp(f"{name}: torch one-layer ckpt vs torch site-only", i, at, es, fs, e1, f1))
            rows.append(cmp(f"{name}: engine F vs torch site-only", i, at, es, fs, *eng_ef(f_loup, at)))
            if lr:
                rows.append(cmp(f"{name}: engine full vs torch full", i, at, ef, ff, *eng_ef(loup, at)))
                rows.append(cmp(f"{name}: engine x0 vs torch site-only", i, at, es, fs, *eng_ef(out / f"{name}_x0.loup", at)))
                ew, fw = es + 3.0 * (ef - es), fs + 3.0 * (ff - fs)
                rows.append(cmp(f"{name}: engine x3 vs torch site+3LR", i, at, ew, fw, *eng_ef(out / f"{name}_x3.loup", at)))
                print(json.dumps({"tag": f"{name}: LR share", "frame": i, "E_LR_meV_at": (ef - es) * 1e3 / len(at),
                                  "F_LR_rms": float(np.sqrt(np.mean((ff - fs) ** 2))),
                                  "F_rms": float(np.sqrt(np.mean(ff ** 2)))}), flush=True)
    (out / "check_split.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
