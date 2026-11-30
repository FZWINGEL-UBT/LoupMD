"""Fast-tier measurements on one GPU (plans/fast-tiers.md). One JSON line per result on stdout and in --out.

  ftbench.py speed  --bundle B --sys water|sto [--n N] [--dt 1e-4] [--steps 500] [--warm 100] [--sustain 1.0]
  ftbench.py eval   --bundle B --set NAME=frames.xyz ...
  ftbench.py md     --bundle B --sys S [--equil-ps 2] [--nve-ps 10] [--dt fs]       NVE drift + RDFs
  ftbench.py blocks --bundle B --sys S [--blocks 20] [--ps 2] [--temp K]            stability (Langevin blocks)
  ftbench.py mts    --pt P --bundle B --sys S --runs M:dt,... [--ps 5]              impulse MTS against plain VV

Cells follow the stage bench (`bench.py` of the A100 screens): sto = SrTiO3 n x n x n with 0.05 A noise (seed 7),
water = near-cubic repeats of the 648-atom frame in data/water.extxyz; Maxwell-Boltzmann velocities, seed 42.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

W = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FT_DATA", W / "data"))
SYS = {  # temperature K, MD dt fs, skin A, bench N
    "sto": (300.0, 1.0, 0.9, 5000),
    "water": (300.0, 0.5, 0.9, 5184),
}
PAIRS = {"water": [("O", "O"), ("O", "H"), ("H", "H")],
         "sto": [("Sr", "O"), ("Ti", "O"), ("O", "O"), ("Sr", "Ti"), ("Ti", "Ti"), ("Sr", "Sr")]}
OUT = None


def emit(**kw):
    s = json.dumps(kw)
    print(s, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(s + "\n")


def env_tag():
    keys = sorted(k for k in os.environ if k.startswith("LOUP_") and k not in ("LOUP_LIB", "LOUP_CACHE_DIR"))
    return ",".join(f"{k}={os.environ[k]}" for k in keys) or "default"


# ----------------------------------------------------------------------------- cells
def sto_unit():
    a = 3.905
    return Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                 cell=[a, a, a], pbc=True)


def near_repeat(src, target):
    n0 = len(src)
    rmax = 6 if target <= n0 * 216 else 96
    best, best_diff = (1, 1, 1), abs(n0 - target)
    for nx in range(1, rmax + 1):
        for ny in range(1, rmax + 1):
            for nz in range(1, rmax + 1):
                if abs(nx - ny) > 1 or abs(ny - nz) > 1 or abs(nx - nz) > 1:
                    continue
                n = n0 * nx * ny * nz
                if abs(n - target) < best_diff:
                    best_diff, best = abs(n - target), (nx, ny, nz)
    return src.repeat(best)


def make_cell(name, target=None):
    target = target or SYS[name][3]
    if name == "sto":
        n = max(1, int(round((target / 5) ** (1 / 3))))
        at = sto_unit().repeat((n, n, n))
        at.positions += np.random.default_rng(7).normal(0.0, 0.05, size=at.positions.shape)
        return at
    return near_repeat(read(DATA / "water.extxyz", index=0), target)


def arrays(at):
    return (np.ascontiguousarray(at.get_positions(), dtype=np.float64),
            np.ascontiguousarray(at.get_velocities() if at.get_velocities() is not None else np.zeros((len(at), 3)),
                                 dtype=np.float64),
            np.ascontiguousarray(at.get_cell().array, dtype=np.float64),
            np.ascontiguousarray(at.get_atomic_numbers(), dtype=np.int32),
            np.ascontiguousarray(at.get_masses(), dtype=np.float64))


def engine(bundle):
    from loupmd import LoupEngine
    return LoupEngine(str(bundle))


def timed(fn, steps):
    t0 = time.perf_counter()
    st = fn(steps)
    return (time.perf_counter() - t0) * 1e3 / steps, st


# ----------------------------------------------------------------------------- speed
def cmd_speed(a):
    T, _, skin, _ = SYS[a.sys]
    at = make_cell(a.sys, a.n)
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=np.random.default_rng(42))
    pos, vel, cell, Z, ms = arrays(at)
    eng = engine(a.bundle)
    t_set = time.perf_counter()
    eng.set_system(Z, ms, skin=skin)
    eng.set_state(pos, vel, cell)
    fn = lambda k: eng.run_nve(k, dt_fs=a.dt)  # noqa: E731
    fn(a.warm)
    setup_s = time.perf_counter() - t_set
    eng.set_state(pos, vel, cell)
    ms_call, st = timed(fn, a.steps)
    blk = max(50, int(a.sustain * 1e3 / max(ms_call, 1e-3)))
    blocks = []
    for _ in range(4):
        eng.set_state(pos, vel, cell)
        blocks.append(timed(fn, blk)[0])
    sus = statistics.median(blocks[1:])
    emit(kind="speed", sys=a.sys, bundle=Path(a.bundle).stem, N=len(at), dt=a.dt, env=env_tag(), tag=a.tag,
         setup_s=round(setup_s, 2), call_ms=ms_call, sus_ms=sus, sus_ns_at=sus * 1e6 / len(at), blocks_ms=blocks,
         block_steps=blk, rebuilds=st.rebuilds, T_end=st.final_temperature_k)


# ----------------------------------------------------------------------------- accuracy
def stress33(s):
    s = np.asarray(s, dtype=np.float64)
    if s.shape == (3, 3):
        return s
    s = s.reshape(6)
    return np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])


def cmd_eval(a):
    eng = engine(a.bundle)
    for spec in a.set:
        name, path = spec.split("=", 1)
        frames = read(path, ":")
        de, df, ds, fmax, n_s = [], [], [], 0.0, 0
        for at in frames:
            pos, _, cell, Z, ms = arrays(at)
            eng.set_system(Z, ms, skin=0.5)
            want_s = "REF_stress" in at.info and all(at.pbc)
            e, f, s = eng.evaluate(pos, cell, compute_stress=want_s)
            de.append((float(e) - float(at.info["REF_energy"])) / len(at))
            d = np.asarray(f) - at.arrays["REF_forces"]
            df.append(d.ravel())
            fmax = max(fmax, float(np.abs(d).max()))
            if want_s:
                ref = np.asarray(at.info["REF_stress"], dtype=np.float64)
                ref = ref.reshape(3, 3) if ref.size == 9 else stress33(ref)
                ds.append((stress33(s) - ref).ravel())
                n_s += 1
        de, df = np.array(de), np.concatenate(df)
        r = dict(kind="eval", bundle=Path(a.bundle).stem, set=name, frames=len(frames),
                 E_rmse_meV_at=float(np.sqrt(np.mean(de ** 2)) * 1e3), E_rmse_centred_meV_at=float(np.std(de) * 1e3),
                 F_rmse_meV_A=float(np.sqrt(np.mean(df ** 2)) * 1e3), F_maxerr_eV_A=fmax)
        if ds:
            ds = np.concatenate(ds)
            r.update(S_rmse_meV_A3=float(np.sqrt(np.mean(ds ** 2)) * 1e3), stress_frames=n_s)
        emit(**r)


# ----------------------------------------------------------------------------- MD observables
def rdf(pos, cell, syms, pairs, r_max=6.0, dr=0.02):
    """Partial g(r) of a cubic / orthorhombic cell (minimum image), on the GPU through torch when available."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = torch.tensor(np.diag(cell), dtype=torch.float64, device=dev)
    X = torch.tensor(pos, dtype=torch.float64, device=dev)
    vol = float(np.prod(np.diag(cell)))
    edges = np.arange(0.0, r_max + dr / 2, dr)
    out = {}
    syms = np.asarray(syms)
    for A, B in pairs:
        ia = torch.tensor(np.nonzero(syms == A)[0], device=dev)
        ib = torch.tensor(np.nonzero(syms == B)[0], device=dev)
        h = torch.zeros(len(edges) - 1, dtype=torch.float64, device=dev)
        for c0 in range(0, len(ia), 1024):
            xa = X[ia[c0:c0 + 1024]]
            d = xa[:, None, :] - X[ib][None, :, :]
            d = d - L * torch.round(d / L)
            r = torch.linalg.norm(d, dim=-1).ravel()
            r = r[(r > 1e-6) & (r < r_max)]
            h += torch.histc(r, bins=len(edges) - 1, min=0.0, max=edges[-1])
        na, nb = len(ia), len(ib)
        shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        g = h.cpu().numpy() / (na * nb / vol * shell)
        out[f"{A}-{B}"] = g
    return 0.5 * (edges[1:] + edges[:-1]), out


def cmd_md(a):
    T, dt_def, skin, _ = SYS[a.sys]
    T = a.temp or T
    dt = a.dt or dt_def
    at = make_cell(a.sys, a.n)
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=np.random.default_rng(42))
    pos, vel, cell, Z, ms = arrays(at)
    eng = engine(a.bundle)
    eng.set_system(Z, ms, skin=skin)
    eng.set_state(pos, vel, cell)
    ch = int(round(100.0 / dt))
    t0 = time.time()
    for c in range(int(round(a.equil_ps * 1000 / dt)) // ch):
        st = eng.run_langevin(ch, dt_fs=dt, temp_k=T, friction_per_fs=0.01, seed=11 + c)
    T_eq = st.final_temperature_k
    syms = at.get_chemical_symbols()
    pairs = PAIRS[a.sys]
    t, et, ep, Ts, gsum, nsnap, bad = [], [], [], [], None, 0, None
    n_ch = int(round(a.nve_ps * 1000 / dt)) // ch
    snap_every = max(1, int(round(a.rdf_every_fs / 100.0)))
    for c in range(n_ch):
        st = eng.run_nve(ch, dt_fs=dt)
        e_tot = st.final_potential_energy_ev + st.final_kinetic_energy_ev
        if not np.isfinite(e_tot) or st.final_temperature_k > 3 * T:
            bad = (c + 1) * ch
            break
        t.append((c + 1) * ch * dt / 1000.0)
        et.append(e_tot)
        ep.append(st.final_potential_energy_ev)
        Ts.append(st.final_temperature_k)
        if (c + 1) % snap_every == 0:
            p, _, _, _ = eng.get_state()
            r, g = rdf(p, cell, syms, pairs)
            gsum = g if gsum is None else {k: gsum[k] + g[k] for k in g}
            nsnap += 1
    n = len(at)
    res = dict(kind="md", sys=a.sys, bundle=Path(a.bundle).stem, tag=a.tag, T=T, N=n, dt=dt, T_equil=T_eq, nve_ps=a.nve_ps,
               blown_at_step=bad, wall_s=round(time.time() - t0, 1))
    if len(t) >= 3:
        tt, ee = np.array(t), (np.array(et) - et[0]) * 1e3 / n
        slope = float(np.polyfit(tt, ee, 1)[0])
        res.update(drift_meV_at_ps=slope, E_tot_std_meV_at=float(np.std(ee - np.polyval(np.polyfit(tt, ee, 1), tt))),
                   E_tot_maxdev_meV_at=float(np.max(np.abs(ee))), T_mean=float(np.mean(Ts)), T_std=float(np.std(Ts)),
                   E_pot_mean_eV_at=float(np.mean(ep)) / n)
    if gsum:
        res["rdf_r"] = [round(float(x), 3) for x in r]
        res["rdf"] = {k: [round(float(x), 4) for x in v / nsnap] for k, v in gsum.items()}
        res["rdf_snapshots"] = nsnap
    emit(**res)


def cmd_blocks(a):
    T0 = a.temp or SYS[a.sys][0]
    dt = a.dt or SYS[a.sys][1]
    at = make_cell(a.sys, a.n)
    pos, _, cell, Z, ms = arrays(at)
    eng = engine(a.bundle)
    eng.set_system(Z, ms, skin=SYS[a.sys][2])
    ch = int(round(100.0 / dt))
    nch = int(round(a.ps * 1000.0 / dt)) // ch
    blown, onsets, t0 = 0, [], time.time()
    for b in range(a.blocks):
        x = at.copy()
        MaxwellBoltzmannDistribution(x, temperature_K=T0, rng=np.random.default_rng(1000 + b))
        eng.set_state(pos, np.ascontiguousarray(x.get_velocities(), dtype=np.float64), cell)
        bad = None
        for c in range(nch):
            st = eng.run_langevin(ch, dt_fs=dt, temp_k=T0, friction_per_fs=0.002, seed=7919 * b + c + 1)
            if not (np.isfinite(st.final_temperature_k) and np.isfinite(st.final_potential_energy_ev)) or \
                    st.final_temperature_k > 3.0 * T0:
                bad = (c + 1) * ch
                break
        if bad is not None:
            blown += 1
            onsets.append(bad)
    emit(kind="blocks", sys=a.sys, bundle=Path(a.bundle).stem, N=len(at), T=T0, dt=dt, blocks=a.blocks, ps=a.ps,
         blown=blown, onsets=onsets, wall_s=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------- impulse MTS
def cmd_mts(a):
    """Impulse MTS (r-RESPA) with E = E_fast + E_LR: a step's force is the one-layer subset's (F) except every M-th
    step, which takes E_fast + M * E_LR (W_M, one ordinary pass); M = 1 is plain velocity Verlet on the full bundle.
    Integration in float64 torch on the GPU, forces from loup_compute_device; the full bundle's energy every
    `--diag-fs` for E_tot."""
    import torch
    sys.path.insert(0, str(W))
    import ftools
    T, dt_def, skin, _ = SYS[a.sys]
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    stem = Path(a.bundle).stem
    f_loup = work / f"{stem}_F.loup"
    if not f_loup.exists():
        ftools.to_one_layer(a.pt, work / f"{stem}_F.pt", f_loup)
    at = make_cell(a.sys, a.n)
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=np.random.default_rng(42))
    pos, vel, cell, Z, ms = arrays(at)
    n = len(at)
    full = engine(a.bundle)
    full.set_system(Z, ms, skin=skin)
    full.set_state(pos, vel, cell)
    ch = int(round(100.0 / dt_def))
    for c in range(int(round(a.equil_ps * 1000 / dt_def)) // ch):
        full.run_langevin(ch, dt_fs=dt_def, temp_k=T, friction_per_fs=0.01, seed=21 + c)
    p0, v0, _, _ = full.get_state()
    dev = "cuda"
    m = torch.tensor(ms, dtype=torch.float64, device=dev)[:, None]
    syms = at.get_chemical_symbols()
    torch.cuda.set_stream(torch.cuda.Stream())  # tensors and engine calls in one stream, in order
    stream = torch.cuda.current_stream().cuda_stream
    engines = {}

    def eng_for(key, path):
        if key not in engines:
            e = engine(path)
            e.set_system(Z, ms, skin=skin)
            engines[key] = e
        return engines[key]

    for spec in a.runs.split(","):
        M_s, dt_s = spec.split(":")
        M, dt = int(M_s), float(dt_s)
        if M == 1:
            e_out = eng_for("full", a.bundle)
            e_in = e_out
        else:
            w_loup = work / f"{stem}_x{M}.loup"
            if not w_loup.exists():
                ftools.scale_lr_bundle(a.bundle, w_loup, float(M))
            e_out = eng_for(f"x{M}", w_loup)
            e_in = eng_for("F", f_loup)
        diag = eng_for("full", a.bundle)
        x = torch.tensor(p0, dtype=torch.float64, device=dev).contiguous()
        v = torch.tensor(v0, dtype=torch.float64, device=dev).contiguous()
        f = torch.zeros_like(x)
        dta = dt * units.fs  # ASE time units

        def force(step):
            f.zero_()
            e = e_out if step % M == 0 else e_in
            e.compute_device(x.data_ptr(), cell, f.data_ptr(), stream=stream, energy=False)

        def e_full():
            g = torch.zeros_like(x)
            e, _ = diag.compute_device(x.data_ptr(), cell, g.data_ptr(), stream=stream, energy=True)
            return e

        n_steps = int(round(a.ps * 1000.0 / dt))
        diag_every = max(M, int(round(a.diag_fs / dt)) // M * M)
        snap_every = max(diag_every, int(round(a.rdf_every_fs / dt)) // diag_every * diag_every)
        force(0)
        ts, et, Ts = [], [], []
        gsum, nsnap, bad = None, 0, None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(1, n_steps + 1):
            v.add_(f / m, alpha=0.5 * dta)
            x.add_(v, alpha=dta)
            force(k)
            v.add_(f / m, alpha=0.5 * dta)
            if k % diag_every == 0:
                ek = float(0.5 * (m * v * v).sum())
                ep = e_full()
                Tk = 2.0 * ek / (3.0 * n * units.kB)
                if not np.isfinite(ep + ek) or Tk > 3 * T:
                    bad = k
                    break
                ts.append(k * dt / 1000.0)
                et.append(ep + ek)
                Ts.append(Tk)
                if k % snap_every == 0:
                    r, g = rdf(x.cpu().numpy(), cell, syms, PAIRS[a.sys])
                    gsum = g if gsum is None else {kk: gsum[kk] + g[kk] for kk in g}
                    nsnap += 1
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        res = dict(kind="mts", sys=a.sys, bundle=stem, N=n, M=M, dt=dt, outer_dt=M * dt, ps=a.ps,
                   blown_at_step=bad, steps=n_steps, wall_ms_per_step=wall * 1e3 / max(k, 1))
        if len(ts) >= 3:
            tt, ee = np.array(ts), (np.array(et) - et[0]) * 1e3 / n
            fit = np.polyfit(tt, ee, 1)
            res.update(drift_meV_at_ps=float(fit[0]), E_tot_std_meV_at=float(np.std(ee - np.polyval(fit, tt))),
                       E_tot_maxdev_meV_at=float(np.max(np.abs(ee))), T_mean=float(np.mean(Ts)),
                       T_std=float(np.std(Ts)))
        if gsum:
            res["rdf_r"] = [round(float(xx), 3) for xx in r]
            res["rdf"] = {kk: [round(float(xx), 4) for xx in vv / nsnap] for kk, vv in gsum.items()}
            res["rdf_snapshots"] = nsnap
        emit(**res)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["speed", "eval", "md", "blocks", "mts"])
    ap.add_argument("--bundle")
    ap.add_argument("--pt")
    ap.add_argument("--sys", default="water")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--sustain", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--equil-ps", type=float, default=2.0)
    ap.add_argument("--nve-ps", type=float, default=10.0)
    ap.add_argument("--rdf-every-fs", type=float, default=500.0)
    ap.add_argument("--blocks", type=int, default=20)
    ap.add_argument("--ps", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--runs", default="1:0.5")
    ap.add_argument("--diag-fs", type=float, default=50.0)
    ap.add_argument("--work", default="mts_work")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    OUT = a.out
    if a.cmd == "speed" and a.dt is None:
        a.dt = 1e-4
    {"speed": cmd_speed, "eval": cmd_eval, "md": cmd_md, "blocks": cmd_blocks, "mts": cmd_mts}[a.cmd](a)


if __name__ == "__main__":
    main()
