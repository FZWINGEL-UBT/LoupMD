#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen STO whole-step reference timing, not a force microbenchmark.

Use benchmark_reference.sh on the staged workstation. Inputs: sto-{40,5000}.xyz
and the corresponding .csv from loup-f-frontier/Reference/initial XYZ dft
(libstdc++ mt19937_64, COM removal and normalization as dynamics.cuh), plus
the released OAM/DPA4C .pt, GRACE -kokkos.npz or stock O/Ti/Sr MACE .loup bundles.
No labels are used.
Native LoupMD fixed-cell Verlet has no virial. Use host-stress for per-step
stress on both engines, or host-ef for energy/forces only. Neither host loop
includes Loup-F's per-step nearest-distance / mobility reductions.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter_ns

import numpy as np
from ase import Atoms, units
from ase.io.extxyz import key_val_str_to_dict
from ase.stress import full_3x3_to_voigt_6_stress

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'loup_f_gate1'))
from benchmark_external_models import DPA4C, GRACE, OAM, require_hash
from compare_forces import sha256

# SHA256 of the frozen QE development start and its libstdc++ start table.
STARTS = {
    40: ('c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451',
         '59414fee0c0fdddd1190bf8c621e47fda417705cca39435c8cbd81c31417c807'),
    5000: ('a51ac871438a31e44f0c6d51e9a2e7e4bcf06800809c37e49791b8e55f7b8f6d',
           '9e2de91c238cbc590bef5ffaba65e54188b35338b6cbb7b186da5b039f5d07f0'),
}
MACE = {
    'omat0-small': ('4a2ffc4f5f79f9f140cd2e2442df56920e142b80a1886c865bce4b47abb620a5', 'omat_pbe'),
    'omat0-medium': ('4bd77d1d4f13312ac58e053cd56df9805a9e9e0e29c73f845bbd87d84717fd53', 'default'),
}
SKIN = 0.5


def start(folder, n):
    xyz, csv = (folder / f'sto-{n}.{ext}' for ext in ('xyz', 'csv'))
    require_hash(xyz, STARTS[n][0])
    require_hash(csv, STARTS[n][1])
    with xyz.open() as f:
        next(f)
        cell = key_val_str_to_dict(next(f).split('Properties=', 1)[0])['Lattice'].T
    a = np.loadtxt(csv, delimiter=',', skiprows=1)
    atoms = Atoms(numbers=a[:, 1], positions=a[:, 3:6], cell=cell, pbc=True)
    return atoms, np.ascontiguousarray(a[:, 2]), np.ascontiguousarray(a[:, 6:])


def mace_bundle(folder, name, prepare):
    from loupmd import _core

    path = folder / f'{name}-stock.loup'
    digest, head = MACE[name]
    require_hash(path, digest)
    info = dict(backend='loupmd', library=_core.library_version(), head=head,
                bundle_sha256=digest, precision='LoupMD release default')
    if prepare:
        from loupmd import kernels
        from loupmd.export.bundle import read_bundle
        meta, _ = read_bundle(path)
        signatures = [v for k, v in meta.items() if k.endswith('.prod_sig')]
        manifest = kernels.load_manifest()
        if not manifest or kernels.missing_signatures(signatures, manifest):
            raise ValueError(f'no release kernel for {path}')
        if (meta['head'], meta['Z'], meta['arch']) != (head, '8,22,38', 'generic'):
            raise ValueError(f'wrong MACE export: {path}')
        info['model_sha256'] = meta['model_sha256']
    return path, info


def oam_calculator(folder, name, device, stress, kernels, neighbour_list, dtype):
    # Hänseroth & Dreßler, arXiv:2611.33538, released JAX MD path. The
    # upstream loader reads the .pt once on CPU; all force work is JAX.
    from ilmlip import jax_md

    if version('ilmlip') != '1.0.0':
        raise ValueError('this runner uses the ILMlip 1.0.0 Verlet interface')
    path = folder / f'{name}.pt'
    require_hash(path, OAM[name])
    model = jax_md.load(path, device=device, dtype=dtype)
    if device == 'gpu' and kernels == 'fused' and not jax_md.fused_available():
        raise RuntimeError('cuEquivariance JAX kernels unavailable; no implicit XLA substitution')
    calc = jax_md.JaxCalculator(model, compute_stress=stress, skin=SKIN, kernels=kernels,
                               neighbour_list=neighbour_list, chunk_atoms=None)
    # 1.0.0 otherwise silently expands the skin after a rapid list expiry.
    calc._skin_max = SKIN
    if calc.device.platform != device or calc.compute_stress != stress:
        raise RuntimeError('wrong calculator device or stress mode')
    packages = ('ilmlip', 'jax', 'jaxlib', 'jax-cuda13-plugin', 'jax-cuda13-pjrt',
                'cuequivariance', 'cuequivariance-jax', 'cuequivariance-ops-jax-cu13',
                'cuequivariance-ops-cu13', 'ase', 'vesin')
    info = dict(backend='ilmlip-jax', head='single', ckpt_sha256=OAM[name], precision=dtype,
                packages={p: version(p) for p in packages}, device=calc.device.device_kind,
                cutoff_A=model.rcut, kernels=kernels, neighbour_list=neighbour_list,
                graph='JAX/XLA automatic; CUDA graph replay not verified')
    return calc, info


def grace_calculator(folder, name):
    # Lysogorskiy et al., https://arxiv.org/abs/2508.17936. Same frozen OMat
    # exports as the CPU accuracy panel. Academic non-commercial use only.
    from grace_runtime import GRACERuntimeCalculator

    packages = {key: version(key) for key in ('grace-runtime', 'grace-runtime-cuda12', 'nvidia-cublas-cu12', 'ase')}
    if packages['grace-runtime'] != '0.1.4' or packages['grace-runtime-cuda12'] != '0.1.4':
        raise ValueError('expected matched GRACE 0.1.4 CUDA12 runtime and plugin')
    path = folder / f'{name}-kokkos.npz'
    require_hash(path, GRACE[name])
    calc = GRACERuntimeCalculator(path, device='cuda', skin=SKIN, num_threads=1)
    backend = calc.backend_info
    if (backend['platform'] != 'cuda' or not backend['native'] or backend['fallback'] is not None
            or calc.dispersion is not None or calc.uq_enabled):
        raise RuntimeError(f'expected native GRACE CUDA forces without dispersion or UQ: {backend}')
    return calc, dict(backend='grace-runtime', device=calc.backend, module=backend, packages=packages,
                      ckpt_sha256=GRACE[name], head='single', precision='release default',
                      neighbour_list='device', license='ASL academic non-commercial use only')


def compact_calculator(folder, name, export):
    """Li et al., arXiv:2608.19041. Compile only a hash-pinned release for inference."""
    packages = {'deepmd-kit': '3.2.1', 'torch': '2.11.0+cu130', 'triton': '3.6.0',
                'vesin': '0.6.2', 'vesin-torch': '0.6.2', 'ase': '3.29.0', 'numpy': '2.2.6'}
    for lib, expected in packages.items():
        if version(lib) != expected:
            raise RuntimeError(f'{lib} must be {expected}, found {version(lib)}')
    source = folder / f'{name}.pt'
    require_hash(source, DPA4C[name])
    from deepmd.calculator import DP
    from deepmd.pt_expt.entrypoints.main import freeze

    compressed = export == 'compact'
    info = dict(backend='deepmd-kit AOTInductor', packages=packages, export=export,
                ckpt_sha256=DPA4C[name], head='single', neighbour_list='vesin')
    if compressed:
        from deepmd.pt_expt.kernels.dpa4c.canonical import op_available
        # The stock wheel may contain only CPU registrations. An optional
        # companion library adds the upstream CUDA dispatch to those schemas.
        if os.environ.get('DP_CUDA_OPERATORS'):
            import ctypes
            operators = Path(os.environ['DP_CUDA_OPERATORS'])
            ctypes.CDLL(str(operators))
            info['operators_sha256'] = sha256(operators)
        if not op_available():
            raise RuntimeError('missing compressed DPA4C CUDA operators')
    # Never publish a generated artifact next to the original checkpoint.
    artifact = Path(os.environ['TMPDIR']) / f'{name}-{export}.pt2'
    if artifact.exists():
        raise FileExistsError(artifact)
    freeze(str(source), str(artifact), lower_kind='graph', with_comm=False, compress=compressed)
    calc = DP(model=artifact, freeze=False, neighbor_graph_method='vesin', neighbor_skin=SKIN)
    runner = calc.dp.deep_eval
    kind = runner.metadata['lower_input_kind']
    if (runner._device.type != 'cuda' or not runner._is_pt2 or runner._pt2_runner is None
            or runner._neighbor_skin != SKIN or runner._neighbor_graph_method != 'vesin'
            or (kind == 'dpa_canonical') != compressed):
        raise RuntimeError(f'wrong DPA4C deployment: {runner._device} {kind} {export}')
    info.update(device=str(runner._device), graph=kind, cutoff_A=calc.dp.get_rcut(),
                compiled_sha256=sha256(artifact))
    return calc, info


def prepare(folder):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('JAX_PLATFORMS') != 'cpu':
        raise RuntimeError('preparation requires CUDA_VISIBLE_DEVICES empty and JAX_PLATFORMS=cpu')
    for n in STARTS:
        atoms, mass, v = start(folder, n)
        print(n, atoms.get_chemical_formula(), hashlib.sha256(v).hexdigest(),
              'T_K', np.einsum('i,ij,ij->', mass, v, v) / ((3*n-3)*units.kB))
    for name in MACE:
        print(name, mace_bundle(folder, name, True)[1])
    import jax
    jax.devices('cpu')
    import cuequivariance_ops_jax
    import cuequivariance_jax
    print('cuEquivariance JAX/FFI import', cuequivariance_jax.__version__, cuequivariance_ops_jax.__version__)
    for name in OAM:
        calc, info = oam_calculator(folder, name, 'cpu', True, 'xla', 'host', 'tf32')
        print(name, calc.model.n_layers, 'layers; CPU table conversion only', info)


def report(step, pe, ke, initial, n):
    print(f'nve step={step} ps={step/1000:.6f} target_K=300.000 T_K={2*ke/((3*n-3)*units.kB):.4f} '
          f'PE_eV={pe:.12g} KE_eV={ke:.10g} dE_meV_at={(pe+ke-initial)*1000/n:.8g}', flush=True)


def measure(args, atoms, mass, v, info, engine=None, calc=None):
    n, steps = len(atoms), args.steps
    native, stress = args.mode == 'native', args.mode == 'host-stress'
    x, cell = atoms.positions, atoms.cell.array
    origin = x.copy()
    half = (0.5 * units.fs / mass)[:, None]
    energies = np.empty((steps + 1, 2))
    if native:
        from loupmd import _core
        it = _core.integrator(_core.LOUP_NVE, dt_fs=1.0, thermo_every=1)
        engine.set_state(x, v, cell)
    properties = ('energy', 'forces', 'stress') if stress else ('energy', 'forces')

    def evaluate(first=False):
        if calc is None:
            return engine.evaluate(x, cell, compute_stress=stress)
        # Request stress explicitly: compute_stress alone leaves ILMlip's
        # lazy stress branch off. Direct call avoids ASE cache hits.
        if first:
            calc.calculate(atoms, properties)
        else:
            calc.calculate(atoms, properties, ['positions'])
        result = calc.results
        return result['energy'], result['forces'], result['stress'] if stress else None

    pe, force, sigma = evaluate(first=True)
    if args.model in OAM and calc.kernels != args.kernels:
        raise RuntimeError('ILMlip fell back from the requested kernels')
    if stress:
        info['initial_stress_eV_A3'] = voigt(sigma)
    ke = 0.5 * np.einsum('i,ij,ij->', mass, v, v)
    energies[0] = pe, ke
    initial = pe + ke
    rebuilds = danger = pipelined = 0
    report(0, pe, ke, initial, n)
    late_step = None
    begin = perf_counter_ns()
    for step in range(0, steps, args.every):
        end = min(step + args.every, steps)
        if native:
            stats = engine.run(end - step, it)
            rows = engine.read_thermo(end - step)
            if len(rows) != end - step or rows['step'][-1] != end:
                raise RuntimeError('incomplete native NVE thermodynamics')
            energies[step+1:end+1, 0] = rows['e_pot']
            energies[step+1:end+1, 1] = rows['e_kin']
            rebuilds += stats.rebuilds
            danger += stats.dangerous_builds
            pipelined += stats.pipelined_steps
        else:
            for i in range(step + 1, end + 1):
                v += half * force
                x += units.fs * v
                pe, force, sigma = evaluate()
                v += half * force
                energies[i] = pe, 0.5 * np.einsum('i,ij,ij->', mass, v, v)
        report(end, *energies[end], initial, n)
        if late_step is None and steps/2 <= end < steps:
            late_step, late = end, perf_counter_ns()
    finish = perf_counter_ns()
    if not np.isfinite(energies).all():
        raise ValueError('nonfinite energy')
    if native:
        x, _, _, _ = engine.get_state()
        info.update(rebuilds_during_run=rebuilds, dangerous_builds=danger, pipelined_steps=pipelined)
    if args.model in GRACE:
        if calc.skin != SKIN or calc.backend_info['fallback'] is not None:
            raise RuntimeError('GRACE changed the requested skin or backend')
        info.update(chunk_atoms=calc.chunksize)
    if args.model in OAM:
        if calc.kernels != args.kernels or calc.skin != SKIN or calc.neighbour_list != args.neighbour_list:
            raise RuntimeError('ILMlip changed the requested kernels, skin or list mode')
        info.update(rebuilds_incl_initial=calc.n_rebuilds, device_builds=calc.n_device_builds,
                    width_overflows=calc.n_overflows, final_edges=int(calc.n_edges))
    if stress:
        info['final_stress_eV_A3'] = voigt(sigma)
    delta = (energies.sum(axis=1) - initial) * (1000.0 / n)
    peak = float(np.max(np.abs(delta)))
    fitted = 12 * np.dot(np.arange(steps+1) - steps*0.5, delta) / ((steps+1)*(steps+2))
    gate = 'NOT_10PS' if steps != 10000 else 'PASS' if peak <= .02 else 'FAIL'
    elapsed = finish - begin
    info.update(wall_start_ns=begin, wall_end_ns=finish, seconds=elapsed/1e9,
                ns_atom_step=elapsed/(steps*n), final_meV_at=delta[-1], max_abs_meV_at=peak,
                fitted_meV_at_ps=fitted*1000/steps, gate10ps=gate,
                T_end_K=2*energies[-1, 1]/((3*n-3)*units.kB), MSD_end_A2=np.sum((x-origin)**2)/n)
    if late_step is not None:
        info.update(late_from_step=late_step, late_ns_atom_step=(finish-late)/((steps-late_step)*n))
    print('REFERENCE', json.dumps(info, allow_nan=False, sort_keys=True), flush=True)


def voigt(stress):
    # ASE order xx yy zz yz xz xy; tensile positive, virial = -V * stress.
    return (full_3x3_to_voigt_6_stress(stress) if stress.ndim == 2 else stress).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('inputs'))
    p.add_argument('--prepare', action='store_true')
    p.add_argument('model', nargs='?', choices=(*MACE, *OAM, *GRACE, *DPA4C))
    p.add_argument('--dp-export', choices=('compact', 'graph'), help='DPA4C only; default compact')
    p.add_argument('--atoms', type=int, choices=STARTS, default=5000)
    p.add_argument('--mode', choices=('native', 'host-stress', 'host-ef'))
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--every', type=int, default=250)
    p.add_argument('--kernels', choices=('fused', 'xla'), help='OAM only; default fused')
    p.add_argument('--neighbour-list', choices=('device', 'host'), help='OAM only; default host')
    p.add_argument('--dtype', choices=('tf32', 'float32'), help='OAM only; default tf32')
    args = p.parse_args()
    if args.prepare:
        return prepare(args.inputs)
    if not args.model or args.steps <= 0 or not 1 <= args.every <= 4096:
        p.error('need a model, positive steps and 1 <= every <= 4096')
    mace = args.model in MACE
    args.mode = args.mode or ('native' if mace else 'host-stress')
    if not mace and args.mode == 'native':
        p.error('only MACE supports LoupMD native NVE')
    if args.dp_export and args.model not in DPA4C:
        p.error('--dp-export is a DPA4C-only option')
    if args.model not in OAM and any((args.kernels, args.neighbour_list, args.dtype)):
        p.error('--kernels, --neighbour-list and --dtype are OAM-only options')
    atoms, mass, v = start(args.inputs, args.atoms)
    engine = calc = None
    if mace:
        from loupmd import _core
        path, info = mace_bundle(args.inputs, args.model, False)
        engine = _core.LoupEngine(path)
        engine.set_system(atoms.numbers, mass, skin=SKIN)
        gpu = engine.info()
        info.update(device=gpu.gpu_name, kernel_signature=gpu.kernel_signature,
                    cutoff_A=gpu.r_max, graph='LoupMD CUDA graph')
    elif args.model in GRACE:
        calc, info = grace_calculator(args.inputs, args.model)
    elif args.model in DPA4C:
        calc, info = compact_calculator(args.inputs, args.model, args.dp_export or 'compact')
    else:
        args.kernels = args.kernels or 'fused'
        args.neighbour_list = args.neighbour_list or 'host'
        args.dtype = args.dtype or 'tf32'
        calc, info = oam_calculator(args.inputs, args.model, 'gpu', args.mode == 'host-stress',
                                    args.kernels, args.neighbour_list, args.dtype)
    info.update(model=args.model, atoms=args.atoms, host=socket.gethostname(), steps=args.steps,
                every=args.every, mode=args.mode, integrator='verlet', dt_fs=1, skin_A=SKIN,
                initial_K=300, seed=42, xyz_sha256=STARTS[args.atoms][0],
                velocity_sha256=hashlib.sha256(v).hexdigest(), virial_every_step=args.mode == 'host-stress')
    measure(args, atoms, mass, v, info, engine, calc)


if __name__ == '__main__':
    main()
