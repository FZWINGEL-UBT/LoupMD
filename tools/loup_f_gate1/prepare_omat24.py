#!/usr/bin/env python3
"""Prepare nested OMat24 DFT screens: 4096, 32768 or 131072 train / 512 validation.

Install numpy, ase and lmdb; use a fresh --outdir outside the repo. For example,
--n-train 131072 --base-raw-dir /path/to/4096/raw --base-raw-dir /path/to/32768/raw
reuses both caches read-only. Missing extension shards go under the new output.
These are screens, not the full distribution.

Barroso-Luque et al., Open Materials 2024, arXiv:2410.12771 §§2.2, 2.4.
https://huggingface.co/datasets/facebook/OMAT24 (CC BY 4.0).
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import zlib

import lmdb
import numpy as np
from ase.data import chemical_symbols
from ase.geometry import find_mic
from ase.stress import voigt_6_to_full_3x3_stress


BASE = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/'
# SHA256 of each complete, uncompressed regular file, in archive order.
SHARDS = {
    ('train', 300): {
        'db_424': '4b92ee5b85e4adb861041f0d0bc597f1ed2022950051f3d247b45075cd658f0a',
        'db_170': 'f125c91ff00f50220555a2808bc28ce161adaa8f8d89e12e80c5e9124f82156d',
        'db_82': '8971f035be78909808dad01afb4429deb17f170aa62b1b542ae8795c3629e574',
    },
    ('train', 500): {
        'db_461': '39dab6205feac07683f9b75b28e0a86fc67e72bebc63d3a50c843e6093afd85c',
        'db_316': '7f409561c81056458721e324ab61c30a2873c3dbd7da0341a47ade9464226026',
        'db_462': 'e955c1d67c475809a4491e28b812db87d46f825df8d73b26f58b32814c2142f6',
    },
    ('train', 1000): {
        'db_314': '8522e2067d165272704780cb590dfbd837e03a94b57cde6bdb888047a12785b4',
        'db_350': '3e7dd60ad5f5861d7a68dc8db2072a6482e5747bb68b39d4330a14036cb792ca',
        'db_332': '86280aacda160f6b7b7ac26b7ce439bc739d8de0743f8f2cd213b1cccdf5e9d3',
    },
    ('val', 300): {'data': '2baad54670f6816ae7f12c0c8094f022bb84b11d883509c118b9c4f7f6a3a41b'},
    ('val', 500): {'data': 'b48f7e074463130ca14700dccb6b20d39495fb41688d762e740ed2b95f9c2e20'},
    ('val', 1000): {'data': 'a8d36fbdf0cba838543cc7aad7b26c4e55d91cf860b1f1e5baf7bf19e803c21e'},
}


# Continue each train archive after the original three members. Keep these
# streams out of the round robin until BOTH original splits are selected.
EXTRA_SHARDS = {
    300: {
        'db_425': '995bcf9c04677a01e77258e6e408af35c1785d7f90e9edc92aaa01c8f84e81e4',
        'db_171': 'ae955b5342382e6980ac90a4e98b37ec4339453d8c88112fd98163df55fafa1b',
        'db_243': 'c3c9af92de360e7e0d9af5b71674719d8ca6d54b6f7b5d64cc5dc654f227cd95',
        'db_116': '7ace40c9b77561c43b25b7aa8dc33246ad79096c0122353ee1296dfcec84b4c0',
        'db_261': '33b531b014652c0d9742695b04d2ab5015181a28e3764d3431bcf7c193a3dcb2',
    },
    500: {
        'db_317': 'f335ad95f6a79fb41ab7e6c948bfc2a9a348b978d1808010f5b88d084b31fb42',
        'db_82': 'be3f1aec5572c523fa3cf3d33e75e1bb37e36cbb41591ff90389859b68fdd80f',
        'db_463': 'a85249794e979320d31adc24241122429579ac0fca52a0875559f32b541754f7',
        'db_39': 'd69b0a8f03556a2633c625f159d31de478588142889849bb1afbc3d47228efe2',
        'db_225': 'e4466f41162a77b830580408a1da8147ac32eaa869dbc01fffb3a28d746c7cf4',
    },
    1000: {
        'db_315': 'a8513b731eb3154194a7cd3664b2f4a67eb5cd4e3d85dcb409029e7210bd6f0f',
        'db_351': '20ce748289c65a366bb52510f86a07492a9a468e091054a0e6969c03f82eabc6',
        'db_333': '4e66a3e6e0ffd35035c80b56bd1ebf055d48aca62fa6feaf6f48f8ab4591b557',
        'db_0': '55436e16c28427a8f95f05afb924225ae52e5fc5acd96d62fa2dd7bec6a5ade6',
    },
}


# The next complete members through ordinal 31 of each 241018 train archive.
# Introduce them only after the nested 32768 rows have been selected.
LARGE_SHARDS = {
    300: {
        'db_83': 'b334c5bb968a4cd66137d7317c484c3db55bcff775ccb55c6711b839640034e2',
        'db_426': '8d5cb3cc9c8b027a6b9e0d3994cf58266de0c856e9820ba9721dd766cd2a1a5b',
        'db_460': '9562c633a9afab7c66c5ed19a7e112f291a0f8efca14597293172a7fbdd0278d',
        'db_172': 'f2f64f53cfaef3243ec2d151d8d62ff1a69985cc8199d46841cead42cd8df4e5',
        'db_442': 'a4571399ae2d84eaac83f5d14098ff9ad7d02213e1cebd7a455d88ad869e1643',
        'db_117': 'd80b933e78dd22ebcf6edcad37cf1c7ea2e7d0dfa8d4fc93cfcd2597e63122d9',
        'db_244': '0524b4597dc44d1820b37eeeaec4387e62a426bde7acd8cbfdf21d977d17bfe4',
        'db_262': 'afcdfcda8e5f61b544b9291b4c12ed8ac7ecc1b45f67f7e3c517a0484d553470',
        'db_84': '5647ebd476ba6984881cc79e02e5d0fae29cc3acc6020b8320479a96c19d517f',
        'db_225': 'a278ebec518dd0134851bb2eedef2ce31b23b23a2e3408cf18aa1440fdcd0e45',
        'db_427': 'c32bbb4c4f427ba7c4f4145312f8d036ad1c9d2255385c7946f57cc117b1456c',
        'db_461': '40f1407309bd40662b779c003c9c0db2b9167604858b1d91ef4bd57c484d5f5c',
        'db_206': '7aa510b80ec9573e8688ebe0644095a666419dc7e2fc283235de5b3a73212eb4',
        'db_152': 'f3575bc061aade919e381b80b0212b887afbacafb87aaf3ecd14c428a5591ef3',
        'db_173': '06dfedaf7b774eb9561a934d5eea4643fafc72bba0beaddaf4d825191b44f107',
        'db_479': 'bf6b89431685d922ebb0c8b317266c9a44390babb84d2035c540bd0be5e17de5',
        'db_118': '65bb4bf5aad711bcee25c5183df1864daed8f2ee03fbb1575a723f4a0210a0c2',
        'db_443': 'e44b27f4c5a23d3b8ea912ff03187795bfd1910e4a52acd1c49e7eec2a13f4ce',
        'db_65': '9a081cabbf23438ec0ff3d927f04db12865cdcd6716d5c801fe6d3622e28aa6e',
        'db_245': 'ce521304344108593eb9392e1c373d3945049e9ee6560f3f1c11e367bffe9a9e',
        'db_0': '6b5e60e174e3e0b0267d04703d154024228b7d9ccea81fb2edd46390552538db',
        'db_388': '2827ec96cf71257a32a68849d88f1d7ca0ce73f0bcf5d9fb4ffd3c9ea7c0a204',
        'db_37': '1e4e73f3e9ad21d6ffc876fa07da9882bc6144b08f74008391770e3160c134c6',
    },
    500: {
        'db_371': '8c0ba68478651fd5e88b13dafe4e2f6514edf2879cdc65df9df807dc2f820023',
        'db_19': 'a004c028c3241e1f3432adc3df2bffd40fb85550750abdbc892fde55cf519fcd',
        'db_83': '16a6f0a6d7d6049ba7d7e9e1e7e7359a271ead6c9e171fe0794ac5b8d002cb1a',
        'db_352': 'c4ddd5929f7333cc0d8aa37623050c27fbaff876c2ab18a11ff4f3e44360c3d4',
        'db_407': '7ad7bc6580ab70f8b2d73a00094b1145c5a787ead7669c6593fc524389b08779',
        'db_464': '80f93051316c2717db42b23872ef990ab45032041e903dbf32e06395ada1f241',
        'db_390': '1f213cf3892ca3b38799c4a0b2ca8e9134d49b067bbffde8e287597ced61451a',
        'db_116': 'd7659c31412e54940cc0c649696666d980334d75665d86113297a79a3e203a62',
        'db_318': 'cea17d9aa11ee19a89a69a7d83ad3fe837f5abed8ca615272611aa81152daec6',
        'db_226': '0846355e5a791ca5923f3c574be322bf66988e15e53f1c144f1f6272a015dc30',
        'db_372': '80f357d3185753cde53a571c166f2b5fa8072b120933350a4971d8a815abcc5a',
        'db_190': '077f0ef5f4ce62b678f2429d04217bd23ab7823d646a713c85c286bf8d95f1dd',
        'db_135': 'd7250bc301d28712f99d1810603422c254fed2fc1fdee77fd9d24420062cc418',
        'db_153': 'a27bdc11f416825d4db8a757d8db1b8c8e7441e8fa3078bbbd036eff95f7a1cb',
        'db_425': '847982aad11af9ecf4de8d55803635412c2ae31d1d3a1f9b15508036bfdfe61f',
        'db_319': '93515a909c643945e072bd46c6ac87d5c57247daa41e48760d0428e4d6f9b1b2',
        'db_84': 'c5891a9ca90548711f1d925d5b5de5ee3d6fd57e25e46551ae54ba739168632f',
        'db_353': '6f7cffeffa21399b24ae4669d66dfb9161eaa3495756517763105ef0ca77bfda',
        'db_408': '4c616b489b87c9dcd9ebf3a05cd94a5d02d2fe528de3ff4fe69422f2e3ca9c65',
        'db_391': 'd0fb1be98c42127357be6d2e58b2d35e20cf9c86b1284d5b057de1b98e406fbb',
        'db_465': '556ef2a12e8b061e8a126626ed9fb06372a76e47eb05f0224c534b796ce9ed66',
        'db_117': 'aa3332ccb64e0ca8399c89a935fcb4eac425d0bdee08307e8c658c3a0a20493a',
        'db_227': '9a9a259ef3b1acb6d83177b5d776d4a4dfc0b5134b0c79c3bec83c83437cb4e2',
    },
    1000: {
        'db_260': '73b4aca0e1d07b60b3601618bd5d6be526858f2cbb0c20e8699f01e1f857927d',
        'db_316': '4837854bbbaa93404b44032f5e3f78ef71ee8f2cff22c7ed9ba4739178351ca6',
        'db_352': '0524c8a90ea4830abdab36592ca1f15be72313ff9c2860011ec39d05c6127bb4',
        'db_1': '177fb4aa3f7c17c959b826b470c4badeef8b244aa0622c05314ccc8327b945a9',
        'db_334': 'd6cdcb2a4940a77ea5d23befa67414671b5da14734b0edc5aec78886aed16e0c',
        'db_206': '73ae269182e0fcab730850016bb86fab01121adb2f023b11b8443c3fbd31de89',
        'db_242': '9120d662e5723eceab2ab3280df795abf4d25f600ea152932f055ff0e61bb832',
        'db_261': 'a07e758970ea2421134517052712286cd6d1c05d634b79220ae224121e322e1e',
        'db_224': '307f8a936e20d1423f85814ee152f9206f9337d60aea727504caac7f67541aaf',
        'db_317': '7b97357c4e91560df3fe2e0c6cd6dac0262fdd0bbb3f853c0d112024e20a2045',
        'db_353': '1edfbf2156feed50da9d763b6e2d3171ef16f7ae7b54e94136b5097b7f6291c4',
        'db_10': 'f4b72892919ee9557e5252d5b05af840709c02c2a32aa14a39608d23be9d04fa',
        'db_189': '1567013efd462abb19835626b5ea77c8cb91770c3d795b65b13c7ac750e2c5f9',
        'db_335': '0fa5fc421bcd2fb0b6ae55ba04c6211a9bbad5ddedd79498058a5c4f7a9e4583',
        'db_207': 'bcefd1094661ad44ac9e9aadc0ad2b78349018dcb83bf7a6ab255ec57d3d69ef',
        'db_477': '998517fd0745d50c884feba9007a633322ec2b5838f59fe596c4a800eaa337cf',
        'db_459': 'be0d1fc44bb3cbe72e0cf4edb08af17160f9b289c4afd0e6c8793d1f0047c369',
        'db_440': '2e3c9e11bbf92b2f5cd05ab9d31cc3f5d68d8fc1e68fdd54db0a3acdddf25989',
        'db_262': '06cbb75cf6f402fe6cfd5aad437675a2dc1a3af6efa6f5d27b4faf480eb55e3b',
        'db_243': 'efd4d52d335d84b26cd46305ed9ef5afc260a3ba2d51247b9067bb8412af7ddb',
        'db_81': '3ec31dd6c7a681f8a3cdfe0722ef130d24ef7213c7360c002ea095433405f175',
        'db_225': '13ceddef1f2412f0c2b47bbb6e4a4292cd446694e837b213ff16fe6d3f92f668',
        'db_100': 'c0219df14991950f6f436d02c30342958dcafa0d57f4926f5b766c92f3c411fb',
        'db_354': 'bd90094944907b1e1f4f4cd048da2630632ad5259f93e096d2b523e55d401ffc',
    },
}


def sha256(path):
    # Workstation data-prep environments use Python 3.10 (no file_digest).
    digest = hashlib.sha256()
    block = memoryview(bytearray(1 << 20))
    with path.open('rb', buffering=0) as f:
        while size := f.readinto(block):
            digest.update(block[:size])
    return digest.hexdigest()


def fetch(raw, split, temp, shards, base_dirs, n_train):
    prefix = '241018/omat/train' if split == 'train' else '241220/omat/val'
    calc = f'rattled-{temp}-subsampled'
    url = f'{BASE}{prefix}/{calc}.tar.gz'
    sources = {}
    needed = {}
    if split == 'train' and n_train >= 32768:
        shards = shards | EXTRA_SHARDS[temp]
        if n_train >= 131072:
            shards = shards | LARGE_SHARDS[temp]
    for i, (db, digest) in enumerate(shards.items(), 1):
        suffix = '' if i == 1 else f'-{i}'
        name = f'{split}-{temp}{suffix}.aselmdb'
        path = next((base / name for base in base_dirs if (base / name).is_file()), raw / name)
        member = f'{calc}/{db}.aselmdb'
        sources[path] = dict(url=url, member=member, sha256=digest, calc_id=calc,
                             sampling_K=temp, split=split)
        if i > 3:
            sources[path]['extension'] = True
            if db in LARGE_SHARDS[temp]:
                sources[path]['added_at_train_size'] = 131072
        if not path.exists():
            if base_dirs and i <= 3:
                raise FileNotFoundError(f'Missing read-only base shard: {path}')
            needed[member] = path
        elif sha256(path) != digest:
            raise ValueError(f'Bad cached SHA256: {path}')
    if not needed:
        return sources

    # Six bounded prefixes, not six multi-GB archives. Never extract paths,
    # links, sparse entries, lock files or any other unlisted tar member.
    cap = 850_000_000 if len(shards) > 8 else 210_000_000 if len(shards) > 3 else 120_000_000
    with urlopen(Request(url, headers={'Range': f'bytes=0-{cap-1}'}), timeout=90) as stream:
        if stream.status != 206 or not 0 < int(stream.headers['Content-Length']) <= cap:
            raise ValueError(f'Expected bounded HTTP range from {url}')
        with tarfile.open(fileobj=stream, mode='r|gz', bufsize=262144) as archive:
            for m in archive:
                if m.isdir() or (m.isfile() and m.size <= 1_000_000 and m.name.endswith(('.aselmdb-lock', '.npz'))):
                    continue
                if not m.isfile() or m.issparse() or not 0 < m.size <= 150_000_000:
                    raise ValueError(f'Unexpected tar member: {m.name}')
                if m.name not in needed:
                    if m.name not in {s['member'] for s in sources.values()}:
                        raise ValueError(f'Unpinned archive member: {m.name}')
                    continue
                path = needed.pop(m.name)
                h = hashlib.sha256()
                with archive.extractfile(m) as db, NamedTemporaryFile(dir=raw) as tmp:
                    while block := db.read(262144):
                        h.update(block)
                        tmp.write(block)
                    if tmp.tell() != m.size or h.hexdigest() != sources[path]['sha256']:
                        raise ValueError(f'Incomplete or changed DB: {m.name}')
                    tmp.flush()
                    path.hardlink_to(tmp.name)
                if not needed:
                    return sources
    raise ValueError(f'Missing archive members: {list(needed)}')


def candidates(sources, split, stack, extension=False):
    # Deterministic shuffle within each shard, even if LMDB insertion order
    # groups related materials. Skip all non-row (non-numeric) metadata keys.
    for path, src in sources.items():
        if src['split'] != split or src.get('extension', False) != extension:
            continue
        name = path.name
        env = stack.enter_context(lmdb.open(str(path), readonly=True, lock=False, subdir=False))
        txn = stack.enter_context(env.begin())
        keys = [k for k in txn.cursor().iternext(values=False) if k.isdigit()]
        keys.sort(key=lambda k: hashlib.sha256(name.encode() + b':' + k).digest())
        src['rows'] = len(keys)
        yield name, txn, iter(keys)


def geometry(z, pos, cell, volume):
    # MIC for skew cells; sorted species-labelled distances are invariant to
    # permutation, cell wrapping, origin and rotation. Include volume as well.
    i, j = np.triu_indices(len(z), 1)
    _, d = find_mic(pos[j] - pos[i], cell)
    pair = 100 * np.minimum(z[i], z[j]) + np.maximum(z[i], z[j])
    order = np.lexsort((d, pair))
    h = hashlib.sha256(np.array([round(volume * 1e6)], dtype='<i8'))
    h.update(pair[order].astype('<i8'))
    h.update(np.rint(d[order] * 1e6).astype('<i8'))
    return h.hexdigest(), float(d.min())


def select(streams, sources, count, seen, train=None):
    selected, rejected = [], Counter()
    if train is not None:
        small_z = set().union(*(r['elements'] for r in train[:512]))
        full_z = set().union(*(r['elements'] for r in train))
    cursor = 0
    for _ in range(count):
        while streams:
            cursor %= len(streams)
            name, txn, keys = streams[cursor]
            key = next(keys, None)
            if key is None:
                streams.pop(cursor)
                continue
            # These pinned ASE DBs store zlib-compressed plain JSON, not pickle.
            row = json.loads(zlib.decompress(txn.get(key)))
            data = row['data']
            if data['calc_id'] != sources[name]['calc_id'] or data['task_type'] != 'Static':
                raise ValueError(f'Unexpected OMat24 calculation in {name}:{key}')
            sid, parent = data['sid'], data['parent_id']
            agm = parent.split('_', 1)[0]
            if not agm.startswith('agm') or not agm[3:].isdigit():
                raise ValueError(f'Unknown Alexandria parent: {parent}')
            if sid in seen['sid'] or agm in seen['agm']:
                rejected['duplicate_sid_or_parent'] += 1
                continue
            z = np.asarray(row['numbers'])
            n = len(z)
            if not (2 <= n <= 32 and 1 <= z.min() and z.max() <= 89 and row['pbc'] == [True]*3):
                rejected['size_species_or_pbc'] += 1
                continue
            elements = sorted(set(row['numbers']))
            if train is not None and not (small_z if len(selected) < 128 else full_z).issuperset(elements):
                rejected['unknown_element'] += 1
                continue
            cell, pos, force, stress = (np.asarray(row[k], float) for k in ('cell', 'positions', 'forces', 'stress'))
            energy = row['energy']  # uncorrected total, NOT energy_corrected_mp2020; trainer fits E0
            if cell.shape != (3, 3) or pos.shape != (n, 3) or force.shape != (n, 3) or stress.shape != (6,):
                raise ValueError(f'Malformed ASE row: {name}:{key}')
            if not all(np.isfinite(a).all() for a in (energy, cell, pos, force, stress)):
                rejected['nonfinite'] += 1
                continue
            volume = float(abs(np.linalg.det(cell)))
            fmax = float(np.linalg.norm(force, axis=1).max())
            smax = float(np.abs(stress).max())
            if not (3 <= volume/n <= 120 and -30 <= energy/n <= 0 and fmax <= 50 and smax <= 0.5):
                rejected['volume_or_label_outlier'] += 1
                continue
            inv = np.linalg.inv(cell)
            if np.linalg.norm(inv, axis=0).max() > 1:
                rejected['cell_height_below_1A'] += 1
                continue
            geom, dmin = geometry(z, pos, cell, volume)
            if dmin < 0.75 or geom in seen['geom']:
                rejected['close_contact_or_duplicate_geometry'] += 1
                continue
            seen['sid'].add(sid)
            seen['agm'].add(agm)
            seen['geom'].add(geom)
            wrapped = (pos @ inv % 1) @ cell
            # ASE Voigt xx yy zz yz xz xy -> full symmetric tensor for both
            # ASE extxyz and the trainer. No pressure sign flip or shear factor.
            tensor = voigt_6_to_full_3x3_stress(stress)
            lines = [str(n), f'Lattice="{numbers(cell.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
                     f'energy={energy!r} stress="{numbers(tensor.flat)}" pbc="T T T" source=dft sid={sid}']
            lines.extend(f'{chemical_symbols[a]} {numbers(p)} {numbers(f)}' for a, p, f in zip(z, wrapped, force))
            selected.append(dict(shard=name, key=int(key), sid=sid, parent_id=parent, agm=agm,
                                 sampling_K=sources[name]['sampling_K'], elements=elements, nsites=n,
                                 geom_sha256=geom, min_pair_A=dmin, energy_eV=energy, max_force_eV_A=fmax,
                                 max_abs_stress_eV_A3=smax, xyz='\n'.join(lines) + '\n'))
            cursor += 1
            break
        else:
            raise ValueError(f'Exhausted eligible shards after selecting {len(selected)}/{count}')
    return selected, rejected


def numbers(values):
    return ' '.join(repr(float(x)) for x in values)


def save(out, train, valid):
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split, rows in (('train', train), ('validation', valid)):
        path = out / f'{split}.xyz'
        with path.open('w', encoding='ascii', newline='\n') as f:
            f.writelines(r['xyz'] for r in rows)
        systems = {tuple(r['elements']) for r in rows}
        pairs = {p for system in systems for p in combinations_with_replacement(system, 2)}
        summary = dict(file=path.name, sha256=sha256(path), n_selected=len(rows),
                       sampling_K=Counter(r['sampling_K'] for r in rows),
                       nsites=Counter(r['nsites'] for r in rows),
                       element_frames=Counter(z for r in rows for z in r['elements']),
                       chemical_systems=len(systems), composition_pairs=len(pairs),
                       unique_parents=len({r['agm'] for r in rows}),
                       min_pair_A=min(r['min_pair_A'] for r in rows))
        if split == 'train':
            train_systems, train_pairs = systems, pairs
        else:
            summary.update(unseen_systems=len(systems - train_systems), unseen_pairs=len(pairs - train_pairs),
                           overlap={k: len({r[k] for r in train} & {r[k] for r in valid})
                                    for k in ('sid', 'agm', 'parent_id', 'geom_sha256')})
        summaries[split] = summary
        print(path, len(rows), 'frames,', len(summary['element_frames']), 'elements,', summary['sha256'])
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir', type=Path, required=True)
    ap.add_argument('--n-train', type=int, choices=(4096, 32768, 131072), default=4096)
    ap.add_argument('--base-raw-dir', type=Path, action='append', default=[],
                    help='reuse cached DBs read-only (repeat for each previous split)')
    args = ap.parse_args()
    out = args.outdir.resolve()
    if any(base.resolve() == out / 'raw' for base in args.base_raw_dir):
        ap.error('Use a fresh output directory distinct from the original split')
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        ap.error('Use a data directory outside the repository')
    raw = out / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    dbs = {}
    for (split, temp), shards in SHARDS.items():
        dbs.update(fetch(raw, split, temp, shards, args.base_raw_dir, args.n_train))
    sources = {path.name: src for path, src in dbs.items()}
    seen = {k: set() for k in ('sid', 'agm', 'geom')}
    with ExitStack() as stack:
        streams = list(candidates(dbs, 'train', stack))
        train, tr_reject = select(streams, sources, 4096, seen)
        valid, va_reject = select(list(candidates(dbs, 'val', stack)), sources, 512, seen, train)
        for target in (32768, 131072):
            if target > args.n_train:
                break
            # Resume the same key iterators and carry forward validation exclusions.
            added = {p: src for p, src in dbs.items() if src.get('added_at_train_size', 32768) == target}
            streams.extend(candidates(added, 'train', stack, extension=True))
            more, rejected = select(streams, sources, target - len(train), seen)
            train.extend(more)
            tr_reject.update(rejected)
    manifest = {
        'dataset': 'https://huggingface.co/datasets/facebook/OMAT24',
        'license': 'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/',
        'citation': 'Barroso-Luque et al., Open Materials 2024, https://arxiv.org/abs/2410.12771',
        'sources': sources, 'validation_correction': 'https://github.com/FAIR-Chem/fairchem/issues/942',
        'changes': 'Static VASP PBE/PBE+U rattled subsamples only. Wrapped Cartesian positions, unchanged cell, converted to extxyz.',
        'units': {'energy': 'ASE energy, uncorrected total eV; no E0 subtraction',
                  'positions_cell': 'Angstrom, cell vectors in rows', 'forces': 'eV/Angstrom, -dE/dr',
                  'stress': 'eV/Angstrom^3, +dE/deps/V = -virial/V; ASE xx yy zz yz xz xy expanded to 3x3'},
        'selection': 'Round robin across shards, keys sorted by SHA256(filename:key); globally unique SID, Alexandria agm prefix and periodic geometry (volume and species-labelled MIC distances at 1e-6). Validation requires only known elements, not known pairs. Small splits are exact prefixes.',
        'rejected': {'train': tr_reject, 'validation': va_reject},
        'splits': save(out, train, valid),
        'small': save(out / 'small', train[:512], valid[:128]),
    }
    for split, rows in (('train', train), ('validation', valid)):
        for r in rows:
            del r['xyz']
        manifest['splits'][split]['selected'] = rows
    if args.n_train > 4096:
        manifest['selection'] += ' Freeze 4096 train and 512 validation first, then resume train with additional shards.'
    if args.n_train == 131072:
        manifest['selection'] += ' Freeze 32768 train before introducing the final training shards.'
    with (out / 'provenance.json').open('w') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
