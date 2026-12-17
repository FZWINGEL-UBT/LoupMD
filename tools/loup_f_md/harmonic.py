#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Local quadratic diagnostic, NOT the nonlinear Verlet gate or equilibrium phonons.

From the worktree root on an authorized workstation, build with the same host
compiler and standard library as loup_f_md, then run under the GPU guard:

nvcc -O3 -std=c++17 -arch=sm_89 --expt-relaxed-constexpr -Iinclude -Isrc \
    tools/loup_f_md/harmonic.cu -ldl -o harmonic
OPENBLAS_NUM_THREADS=1 python3 tools/loup_f_md/harmonic.py --native ./harmonic \
    --ckpt MODEL.loupf --head matpes --xyz sto-40.xyz --seeds 42 43 44

One JSON record per seed. The time grid includes 0 and all 10,000 endpoints.
Exact energy is constant analytically; the reported reconstruction residual
can be huge for a saddle, due to cancellation of exponential kinetic and
potential terms. The stable-only sensitivity never redistributes removed KE.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


STEPS = 10000


def digest(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as src:
        for chunk in iter(lambda: src.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def native(args):
    cmd = [args.native, args.ckpt, args.head, args.xyz, str(args.frame), *map(str, args.seeds)]
    data = subprocess.check_output(cmd)
    line, idx = data.index(b'\n'), 0
    meta = json.loads(data[:line])
    tape = np.frombuffer(data, dtype='<f8', offset=line + 1)
    if not np.isfinite(tape).all():
        raise ValueError('non-finite native output')
    n = meta['N']
    mass = tape[:n]
    idx += n
    ref = None
    if meta['has_labels']:
        ref = tape[idx:idx+3*n]
        idx += 3*n
    velocities = tape[idx:idx+3*n*len(args.seeds)].reshape(len(args.seeds), 3*n)
    idx += velocities.size
    forces = tape[idx:].reshape(2, 6*n+1, 3*n)
    meta.update(ckpt_sha256=digest(args.ckpt), xyz_sha256=digest(args.xyz), frame=args.frame,
                head=args.head, force_tape_sha256=hashlib.sha256(forces).hexdigest())
    return meta, mass, ref, velocities, forces


def save_start(path, meta, mass, velocities, seeds):
    """Publish a complete archive by hard link; even concurrent writers cannot replace it."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp)/'start.npz'
        np.savez(part, masses=mass, velocities=velocities, seeds=np.asarray(seeds, dtype=np.int64),
                 xyz_sha256=meta['xyz_sha256'], mass_sha256=hashlib.sha256(mass).hexdigest(),
                 velocity_sha256=[hashlib.sha256(v).hexdigest() for v in velocities],
                 metadata=json.dumps(meta, allow_nan=False))
        os.link(part, path)


def modes(forces, mass, fine):
    """H_ij = -dF_i/dx_j. Remove only the three known rigid translations."""
    coarse, narrow = (forces[:, 1:-1:2] - forces[:, :-1:2]) / np.array([4*fine, 2*fine])[:, None, None]
    h = ((4*narrow - coarse) / 3).T
    f = forces[1, -1]
    norm = np.linalg.norm(h)
    change = np.linalg.norm(coarse - narrow) / norm
    asym = np.linalg.norm(h - h.T) / norm
    translation = np.abs(h.reshape(f.size, -1, 3).sum(axis=1)).max()
    repeat = np.linalg.norm(forces[0, -1] - f)
    if change > 1e-4 or asym > 1e-4 or translation > 1e-5 or repeat > 1e-7:
        raise ValueError(f'unreliable FP64 stencil: {change=} {asym=} {translation=} {repeat=}')
    root = np.repeat(np.sqrt(mass), 3)
    dynamical = (h + h.T) * 0.5 / root[:, None] / root
    translations = root[:, None] * np.tile(np.eye(3), (mass.size, 1))
    internal = np.linalg.qr(translations, mode='complete')[0][:, 3:]
    lam, rotation = np.linalg.eigh(internal.T @ dynamical @ internal)
    basis = internal @ rotation
    b = basis.T @ (f/root)
    info = dict(step_rel=change, symmetry_rel=asym, translation_max_eV_A2=translation,
                center_repeat_norm_eV_A=repeat, force_rms_eV_A=np.sqrt(np.mean(f*f)),
                net_force_eV_A=f.reshape(-1, 3).sum(axis=0).tolist(),
                force_reconstruction_norm_eV_A=np.linalg.norm(root*(basis @ b) - f),
                min_eig_eV_A2_u=lam[0], max_eig_eV_A2_u=lam[-1],
                negative_modes=int((lam < 0).sum()), zero_modes=int((lam == 0).sum()),
                translations_removed=3)
    return info, lam, basis, b


def exact(t, lam, b, u):
    """q'' = b - lambda*q, q(0) = 0, q'(0) = u. Half angles avoid 1-cos loss."""
    w = np.sqrt(np.abs(lam))
    half = t[:, None] * (0.5*w)
    s, c = np.sin(half), np.cos(half)
    negative = lam < 0
    if negative.any():
        s[:, negative] = np.sinh(half[:, negative])
        c[:, negative] = np.cosh(half[:, negative])
    # sin(wt/2)/w (sinh for imaginary frequencies), including its limit at w=0.
    a = s / np.where(w == 0, 1, w)
    a[:, w == 0] = 0.5*t[:, None]
    drift = 2*a*c
    return u*drift + 2*b*a*a, u*(1 - 2*lam*a*a) + b*drift


def energy(q, v, lam, b, u):
    # Physical PE + KE minus its initial value. E0 cancels, but -b.q does not.
    return (0.5*(v-u)*(v+u) + q*(0.5*lam*q-b)).sum(axis=1)


def trajectory(lam, b, u, dt, mass):
    """Kick-drift-kick in the orthonormal mass coordinates; no energy correction."""
    q, v = np.zeros_like(u), u.copy()
    qs = np.empty((500, u.size))
    vs = np.empty_like(qs)
    factor = 1000 / mass.size
    peak = peak_step = signed = residual = invariant = 0
    disp_vv = disp_exact = state_error = 0
    scale = np.sqrt(mass.sum())
    for start in range(1, STEPS+1, len(qs)):
        for i in range(len(qs)):
            v += (0.5*dt)*(b-lam*q)
            q += dt*v
            v += (0.5*dt)*(b-lam*q)
            qs[i], vs[i] = q, v
        qe, ve = exact(dt*np.arange(start, start+len(qs)), lam, b, u)
        de = factor*energy(qs, vs, lam, b, u)
        j = int(np.abs(de).argmax())
        if abs(de[j]) > peak:
            peak, peak_step, signed = abs(de[j]), start+j, de[j]
        residual = max(residual, factor*np.abs(energy(qe, ve, lam, b, u)).max())
        # Independent check: for the affine oscillator VV exactly preserves
        # E - h^2 ||b-lambda*q||^2/8, not E itself. Never used as the peak.
        expected = (factor*dt**2/8) * ((b-lam*qs)**2 - b*b).sum(axis=1)
        invariant = max(invariant, np.abs(de-expected).max())
        disp_vv = max(disp_vv, np.linalg.norm(qs, axis=1).max()/scale)
        disp_exact = max(disp_exact, np.linalg.norm(qe, axis=1).max()/scale)
        state_error = max(state_error, np.linalg.norm(qs-qe, axis=1).max()/scale)
    return dict(max_abs_meV_at=peak, peak_step=peak_step, signed_peak_meV_at=signed,
                final_meV_at=de[-1], vv_invariant_residual_meV_at=invariant,
                analytic_exact_excursion_meV_at=0, exact_reconstruction_residual_meV_at=residual,
                peak_mass_rms_displacement_A=disp_vv, exact_peak_mass_rms_displacement_A=disp_exact,
                peak_mass_rms_position_error_A=state_error)


def compare(lam, b, u, dt, mass):
    saddle = bool((lam < 0).any())
    unstable = int((lam*dt**2 >= 4).sum())
    result = dict(modes=lam.size, initial_KE_eV=0.5*(u @ u), quadratic_saddle=saddle,
                  verlet_outside_stability_modes=unstable,
                  max_growth_efolds=STEPS*dt*np.sqrt(max(0, -lam.min())))
    try:
        with np.errstate(over='raise', invalid='raise'):
            result.update(trajectory(lam, b, u, dt, mass))
    except FloatingPointError:
        if not (saddle or unstable):
            raise
        result.update(max_abs_meV_at=None, status='divergent: exceeds FP64 range')
    return result


def records(meta, mass, ref, velocities, forces, seeds, all_modes):
    info, lam, basis, b = modes(forces, mass, meta['fine_A'])
    f = forces[1, -1]
    if ref is not None and ref @ ref > 0:
        info.update(force_projection_onto_labels=(f @ ref)/(ref @ ref),
                    force_label_rmse_eV_A=np.sqrt(np.mean((f-ref)**2)))
    dt = meta['fs']  # 1 fs in native ASE time units
    freq = 1000*dt*np.sqrt(np.abs(lam))/(2*np.pi)
    info.update(max_THz=freq[-1] if lam[-1] > 0 else None, dt_fs=1, steps=STEPS,
                scope='local quadratic only; not a nonlinear NVE gate or equilibrium phonons')
    positive = lam > 0
    root = np.repeat(np.sqrt(mass), 3)
    for seed, velocity in zip(seeds, velocities):
        u = basis.T @ (root*velocity)
        temp = (u @ u) / (u.size*meta['kb'])
        momentum = mass @ velocity.reshape(-1, 3)
        if np.linalg.norm(momentum) > 1e-10 or abs(temp-meta['temp_K']) > 1e-9:
            raise ValueError('inconsistent initial momentum or kinetic energy')
        out = dict(meta, **info, velocity_seed=seed, velocity_sha256=hashlib.sha256(velocity).hexdigest(),
                   initial_momentum=momentum.tolist(), projected_temp_K=temp,
                   velocity_projection_residual=np.linalg.norm(basis @ u - root*velocity),
                   nonpositive_KE_fraction=(u[~positive] @ u[~positive])/(u @ u),
                   nonpositive_force2_fraction=(b[~positive] @ b[~positive])/(b @ b) if b @ b else None,
                   full=compare(lam, b, u, dt, mass))
        # Signed frequencies: negative denotes an imaginary frequency. The sign
        # of each eigenvector is arbitrary but the product b_i*u_i is invariant.
        out['projections'] = [dict(mode=i, eig_eV_A2_u=val, signed_THz=np.sign(val)*freq[i],
                                   b_eV_A_sqrt_u=b[i], u_sqrt_eV=u[i], KE_eV=0.5*u[i]**2)
                              for i, val in enumerate(lam) if all_modes or val <= 0 or i >= lam.size-5]
        if not positive.all() and positive.any():
            out['positive_modes_only_diagnostic_no_rescale'] = compare(
                lam[positive], b[positive], u[positive], dt, mass)
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--native', required=True, help='path to the standalone harmonic CUDA executable')
    p.add_argument('--ckpt', required=True, type=Path)
    p.add_argument('--head', required=True)
    p.add_argument('--xyz', required=True, type=Path)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--all-modes', action='store_true', help='default: nonpositive and five highest modes')
    p.add_argument('--save-start', type=Path, help='save native masses and velocities to a new .npz for harmonic_external.py')
    args = p.parse_args()
    if args.save_start is not None:
        if args.save_start.suffix != '.npz' or args.save_start.exists():
            p.error('--save-start requires a new .npz path')
        if len(set(args.seeds)) != len(args.seeds):
            p.error('--save-start requires unique seeds')
    meta, mass, ref, velocities, forces = native(args)
    if args.save_start is not None:
        save_start(args.save_start, meta, mass, velocities, args.seeds)
    for row in records(meta, mass, ref, velocities, forces, args.seeds, args.all_modes):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
