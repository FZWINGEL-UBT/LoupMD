"""Verify emitted frames against TRAIN LMDBs without calling record or serialize."""

import csv
import hashlib
import re
from collections import Counter, defaultdict
from multiprocessing import get_context

import lmdb
import numpy as np

import boundary
import radial_scan as scan
from census import raw, read, sha, sources
from geometry import decode, geometry


def chemistry(form):
    return tuple(re.findall('[A-Z][a-z]?', form))


def check_shard(item):
    name, rows = item
    assert sources[name]['split'] == 'train'
    result = []
    with lmdb.open(str(raw/name), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for row, frame in rows:
            r = read(txn.get(row['key'].encode()))
            info = r['data']
            assert info['task_type'] == 'Static' and info['calc_id'] == sources[name]['calc_id']
            uid, parent = boundary.identity(frame[1])
            assert uid == row['uid'] == info['sid'] and uid.startswith(info['parent_id']+'_')
            assert parent == row['parent'] == info['parent_id'].split('_')[0]
            assert info['parent_prototype_label'] == row['family']
            assert sources[name]['sampling_K'] == int(row['temperature_K'])
            z, cell, pos, force, energy, stress = decode(frame)
            n = len(z)
            assert r['pbc'] == [True]*3 and b'source=dft sid=' in frame[1]
            assert 2 <= n <= 64 and n == int(row['sites']) and z == bytes(r['numbers'])
            assert scan.vocab.issuperset(z)
            assert row['reduced_formula'] == boundary.formula(bytes(sorted(z)))
            assert np.array_equal(cell, np.asarray(r['cell']).reshape(3, 3))
            original = np.asarray(r['positions'], float)
            shift = (pos-original) @ np.linalg.inv(cell)
            assert np.abs((shift-np.rint(shift)) @ cell).max() < 1e-10
            assert energy == r['energy'] and -30 <= energy/n <= 5
            assert np.array_equal(force, r['forces'])
            peak = float(np.linalg.norm(force, axis=1).max())
            assert peak <= 50 and abs(peak-float(row['peak_eVA'])) < 1e-10
            weight = min(1., (35/peak)**1.5) if peak else 1.
            assert float(frame[1].split(b' weight=')[1]) == float(f'{weight:.9g}')
            xx, yy, zz, yz, xz, xy = r['stress']
            assert np.array_equal(stress, [xx, xy, xz, xy, yy, yz, xz, yz, zz])
            maximum = float(np.abs(stress).max())
            assert maximum <= 2
            hashes, d, _, volume, recip, _ = geometry(z, cell, original)
            assert hashes[0].hex() == row['raw_mic_sha256']
            printed, d2, *_ = geometry(z, cell, pos)
            assert min(d, d2) >= .75 and 3 <= volume <= 120 and recip <= 1
            assert (d, volume, recip) == tuple(float(row[k]) for k in ('min_A', 'volume_A3_per_atom', 'reciprocal_max'))
            feature = scan.environments(z, cell, pos)
            assert feature
            result.append((set(hashes+printed), feature, maximum, peak, min(d, d2), n))
    return result


def verify(out, targeted):
    xyz, ledger = out/'omat24.xyz', out/'omat24.csv'
    ids, parents, forms, families, systems = set(), set(), set(), set(), set()
    temperature = Counter()
    shards = defaultdict(list)
    with ledger.open() as fp:
        for i, (row, frame) in enumerate(zip(csv.DictReader(fp), boundary.frames(xyz), strict=True)):
            assert int(row['frame']) == i
            assert hashlib.sha256(frame[0]+frame[1]+b''.join(frame[2])).hexdigest() == row['frame_sha256']
            ids.add(row['uid'])
            parents.add(row['parent'])
            forms.add(row['reduced_formula'])
            families.add(row['family'].split(':')[0])
            systems.add(chemistry(row['reduced_formula']))
            temperature[row['temperature_K']] += 1
            shards[row['shard']].append((row, frame))
    # The whole append is composition-disjoint from BOTH previous heads and
    # every panel, not just novel panel formulas. Even a reoriented, translated,
    # reordered or replicated structure preserves its reduced formula.
    assert len(ids) == len(parents) == len(forms) == sum(temperature.values()) == 131072
    assert ids.isdisjoint(scan.ids) and parents.isdisjoint(scan.parents) and forms.isdisjoint(scan.forms)
    seen, coverage = set(), Counter()
    atoms = rare = novel = checked = 0
    limits = (1, 2, 3, 5, 10, 35, 50)
    peaks = Counter({k: 0 for k in limits})
    max_stress = max_force = 0
    minimum = float('inf')
    with get_context('fork').Pool(scan.WORKERS) as pool:
        for batch in pool.imap_unordered(check_shard, shards.items()):
            for hashes, feature, stress, peak, d, n in batch:
                assert seen.isdisjoint(hashes) and scan.held.isdisjoint(hashes)
                assert scan.prior_mic.isdisjoint(hashes)
                seen.update(hashes)
                coverage.update(feature)
                support = min(scan.prior[code] for code in feature)
                rare += support < 10
                novel += support == 0
                max_stress = max(max_stress, stress)
                max_force = max(max_force, peak)
                minimum = min(minimum, d)
                atoms += n
                checked += 1
                for k in limits:
                    peaks[k] += peak <= k
    assert checked == len(ids)
    combined = hashlib.sha256()
    for path in (scan.old/xyz.name, targeted/xyz.name, xyz):
        with path.open('rb') as fp:
            while block := fp.read(1 << 20):
                combined.update(block)
    scan.audit.update(uid_overlap=0, parent_overlap=0, formula_overlap=0, geometry_overlap=0,
                      total_frames=scan.audit['prefix_frames']+checked,
                      geometry_guard='Reduced formulas disjoint across entire prefix, evaluation and append boundary; raw and printed MIC/Cartesian/fractional SHA256 against evaluation, append and prefix raw MIC.',
                      coordination='Distinct frames per (center Z, nearest in-shell Z or 0, min(CN,16)); all periodic images within 1.2 times summed ASE covalent radii, excluding zero self.',
                      prefix_environment_types=len(scan.prior), extra_environment_types=len(coverage),
                      new_environment_types=len(coverage.keys()-scan.prior.keys()),
                      extra_frames_with_new_environment=novel, extra_frames_with_support_lt10=rare,
                      extra_prototype_families=len(families), extra_chemical_systems=len(systems),
                      extra_frames_peak_le_eVA=peaks, extra_frames_by_sampling_K=temperature,
                      omat24=dict(extra_xyz_sha256=sha(xyz), extra_csv_sha256=sha(ledger),
                                  concatenated_xyz_sha256=combined.hexdigest(), extra_bytes=xyz.stat().st_size,
                                  extra_atoms=atoms, extra_frames=checked, train_raw_label_checks=checked,
                                  extra_parents=len(parents), extra_formulas=len(forms), min_distance_A=minimum,
                                  max_force_eVA=max_force, max_abs_stress_eVA3=max_stress))
