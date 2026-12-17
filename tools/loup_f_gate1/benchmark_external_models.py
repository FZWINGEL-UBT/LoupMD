"""Pinned releases for benchmark_external.py. Inference only, no fitting or energy shifts."""

from importlib.metadata import version
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from compare_forces import sha256

# Hänseroth & Dreßler, arXiv:2611.33538, OAM models, final stage OMat24.
# https://jhaens.github.io/ilmlip/models.html ; PolyForm Noncommercial 1.0.0.
# models.json SHA256 31107cdf10f991fe73f1224c6297c9893028741fd6e480713229d86d015702dd
ILMLIP = 'https://github.com/jhaens/ilmlip-models/releases/download/v1.0'
OAM = {
    'OAM-XS-omat': 'f4f48de9d7bd80e33cbf7543cb86dbacae678da491a2389293bd14c8d96ab21a',
    'OAM-S-omat': 'a5323a8d111e0d9953d3b59095e9deb8e1628768c5c26e2b2786fd29b587701f',
    'OAM-M-omat': 'd91134cb05f478fc0dbd7c8f110ce02b5753b8cd898069a67eaed9426d666b0e',
}
# Li et al., arXiv:2608.19041, DPA4C. Paper artifacts, NOT the empty
# deepmodelingcommunity/DPA4C-OMat repository. No license declared on this card.
COMPACT = 'https://huggingface.co/OutisLi/DPA4C-Paper/resolve/61a5c3c281109fd8375556ee2b21e7d5c67a8cad'
DPA4C = {
    'DPA4C-Nano-OMat24': 'f1309e91d626bc5ad5084a9bb07a8a2113f39cea15030031f78c41f95a0262bd',
    'DPA4C-Mini-OMat24': '49a341ffb2aba4c37574416633ca193e67acddf1243df9607a5dc3a4a9fdacf0',
    'DPA4C-Neo-OMat24': '42ca30abc081ce4b3105affac7ad5aabe63467e7b0a67e360e7d87a51ded3a26',
    'DPA4C-Air-OMat24': '8029abfc5c4a7177101915c8a25338dc2bcae1b2ddf396c731a94b1b42c391c9',
    'DPA4C-Plus-OMat24': '58b1e4e180e6c45a85d967c7b2b3ce52d76557b195ca6e66407bcd6a5b928360',
}
# Separate, noncompact DPA4 series: https://huggingface.co/deepmodelingcommunity/DPA4-OMat24
# CC BY-NC 4.0; gradient forces. Digests for both HF repositories are LFS SHA-256.
STANDARD = 'https://huggingface.co/deepmodelingcommunity/DPA4-OMat24/resolve/173bfd5a26f90a756ee891777270ef117078d9be'
DPA4 = {
    'DPA4-Nano-OMat24-v20260805': 'ded047546c2b44a50e2c850680d77279e2bf3e107c10f1c2fe39a5c344e693f6',
    'DPA4-Mini-OMat24-v20260805': '13edeea63448c0f8a0b38e08fd8ba196fb1e2fad5f12486b1cd23320829da268',
}
# GRACE: Lysogorskiy et al., arXiv:2508.17936, OMat24. Use exported kokkos.npz
# files, not energy-finetuned (-ft-E) or Alexandria/MPtrj (-ft-AM) variants.
# Models and runtime: academic non-commercial use only, ASL §13.
# https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models
# https://github.com/ICAMS/grace-runtime/blob/master/LICENSE.md
# Match the 0.1.4 runtime registry. Its legacy 2L is kk-legacy-v1, not
# kk-legacy-v2 (format 3 changes the layer-norm epsilon near the cutoff and
# requires a newer runtime; see the foundation repository's CHANGELOG.md).
GRACE_REPO = 'https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve/928a4d625f514d7eef9fb95587f8eaba6aa4c8dc/kokkos'
GRACE = {
    'GRACE-1L-OMAT': '1255e74d9851cb4a8543b58e75499d9b5d0b99236ad9f65abfcebad1b7c8950b',
    'GRACE-1L-OMAT-medium-base': '0b8506915a68537a03d5abf105bd867f72702202858edc3be539f9164520d839',
    'GRACE-1L-OMAT-large-base': '1eb8c7cfe0a931445772f59b5745bd7e19d41942e8214a4b1c3622319168dbd9',
    'GRACE-2L-OMAT': '37501f76d03d61293a43a3c4a756977271391ad54d58105aecb7662e0ae051e9',
    'GRACE-2L-OMAT-medium-base': 'e70ac2df552fd95168184b8850749815163d298f0e925439648c7fb1b30711b6',
    'GRACE-2L-OMAT-large-base': '548673865a541cec72b36ace24e68b6d914ee73fa2bf5014020c3fdb797b0c41',
    'GRACE-3L-OMAT-large': '9f62dd08e5adf1fd0dc9ae56383694bc7073f4690f58a6d2ac10dd5bb6a67d6a',
}
CHECKPOINTS = OAM | DPA4C | DPA4 | GRACE


def require_hash(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'{path}: wrong SHA256; expected {digest}')


def load(name, folder, fetch):
    """Use explicit paths and calculators. Never auto-select an engine or fetch a substitute."""
    packages = {'numpy': '2.2.6', 'ase': '3.29.0'}
    if name in GRACE:
        packages['grace-runtime'] = '0.1.4'
        repo = GRACE_REPO
        path = folder / f'{name}-kokkos.npz'
    else:
        packages.update({'vesin': '0.6.2', 'torch': '2.11.0+cpu'})
        path = folder / f'{name}.pt'
        if name in OAM:
            packages['ilmlip'] = '1.0.0'
            repo = ILMLIP
        else:
            packages.update({'deepmd-kit': '3.2.1', 'e3nn': '0.5.9', 'vesin-torch': '0.6.2', 'mpich': '5.0.2'})
            repo = COMPACT if name in DPA4C else STANDARD
    for package, expected in packages.items():
        if version(package) != expected:
            raise ValueError(f'{name} requires {package}=={expected}, found {version(package)}')

    url = f'{repo}/{path.name}'
    digest = CHECKPOINTS[name]
    if fetch and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / path.name
            with urlopen(url, timeout=60) as src, part.open('xb') as out:
                shutil.copyfileobj(src, out)
            require_hash(part, digest)
            part.replace(path)
    else:
        require_hash(path, digest)
    info = dict(model=name, head='single', ckpt_sha256=digest, url=url, packages=packages,
                device='cpu', precision='float32', dispersion_added=False, threads=1)
    if name in GRACE:
        # The CPU C++ kernels use FP32 networks. The official ASE calculator
        # undoes the neighbor permutation and converts the LAMMPS virial to
        # ASE stress (-W/V, xx yy zz yz xz xy). Do not convert a second time.
        from grace_runtime import GRACERuntimeCalculator, _core, registry

        entry, = (m for m in registry.load_entries()['models'] if m['name'] == name)
        if entry['sha256'] != digest:
            raise ValueError(f'{name}: checkpoint differs from the native runtime registry')
        calc = GRACERuntimeCalculator(path, device='cpu', num_threads=1, skin=0.5)
        if calc.device != 'cpu' or calc.backend_info['fallback'] is not None:
            raise RuntimeError(f'{name}: expected native GRACE CPU, got {calc.backend_info}')
        info.update(engine='grace_runtime.GRACERuntimeCalculator', species=calc.model.elements,
                    library_sha256=sha256(Path(_core._ext.__file__)), cpu_module=_core.cpu_module,
                    registry_url=entry['url'], neighbor_backend=calc.neighbor_backend, initial_skin_A=calc.skin,
                    license='Academic Software Licence, academic non-commercial use only')
    elif name in OAM:
        # v1.0.0 ilmlip/cpu.py: torch deserializes and packs weights; C++/OpenMP
        # does the forward and backward. No auto fallback, D3 or extra ZBL.
        from ilmlip.cpu import CpuCalculator, library

        calc = CpuCalculator(path, dtype='float32', compute_stress=True, n_threads=1,
                             skin=0.5, async_rebuild=False)
        if (calc.engine, calc.device, calc.model.dtype.name, calc.model_stress) != ('cpp', 'cpu', 'float32', True):
            raise RuntimeError('Expected native CPU float32 with stress')
        info.update(engine='ilmlip.cpu.CpuCalculator', library_sha256=sha256(library()),
                    species=calc.model.species, initial_skin_A=0.5, async_rebuild=False)
    else:
        # DeePMD-kit 3.2.1 deepmd/calculator.py: DP.eval on a released .pt,
        # not a trainer or a target-specific .pt2. CPU reference latency only.
        os.environ.update(DP_INTRA_OP_PARALLELISM_THREADS='1', DP_INTER_OP_PARALLELISM_THREADS='1',
                          DP_COMPILE_INFER='0', DP_TRITON_INFER='0')
        from deepmd.calculator import DP

        calc = DP(model=path, freeze=False, neighbor_skin=0.5)
        backend = type(calc.dp.deep_eval).__module__
        expected = 'pt_expt' if name in DPA4C else 'pt'
        if backend != f'deepmd.{expected}.infer.deep_eval':
            raise RuntimeError(f'{name}: unexpected DeepMD backend {backend}')
        info.update(engine=backend, species=calc.dp.get_type_map(), neighbor_skin_A=0.5, freeze=False)
    return calc, info
