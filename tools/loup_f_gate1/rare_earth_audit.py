#!/usr/bin/env python3
"""CPU-only TRAIN label and provenance audit. No models, no evaluation labels.

  python rare_earth_audit.py --cache-root CACHE --data DATA --outdir FRESH

CACHE holds the original million, targeted and radial TRAIN releases, DATA
holds diverse65, the official TRAIN members and the locked ID veto. Output
XYZs are byte-preserving paired TRAIN probes, NOT validation or replay data.
For residuals use the native checkpoint evaluator separately on each side;
never fit, select checkpoints or claim out-of-sample accuracy on these probes.

Barroso-Luque et al., arXiv:2410.12771 §§2.2.2–2.3 (OMat24); Kaplan et al.,
arXiv:2503.04070 (MatPES). U-condition is a composition proxy, not an INCAR.
initial_magmoms is an ASE field, not evidence of final spin or convergence.
FAIR's reference inputs (github.com/facebookresearch/fairchem, packages/
fairchem-data/fairchem-data-omat/src/fairchem/data/omat/vasp/):
PBE54Base.yaml names Ce, Eu, Gd vs most other lanthanides' _3 PAWs;
OMat24StaticSet.yaml sets ISPIN=2 and applies U to certain d states only.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import lmdb
import numpy as np
import orjson

import prepare_diverse as diverse
import prepare_million as baseline

LOCK = '4d7bf040ff188fcbd15e5ab597a5bcece2a0d9fbd92dfa05091fafbe66ea8b84'
ARMS = 'db4147616331d8d1754fdf06a184e5fc0424b51afa30195ddb78e41792a52036'
TARGET = ('Ce', 'Eu', 'Gd')
LN = 'La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu'.split()
LN_RE = re.compile('|'.join(LN))
HUBBARD = set('Co Cr Fe Mn Mo Ni V W'.split())
SEED = 'loup-f-lanthanides-v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def inputs(root, data):
    locked = data/'independent/locked'
    baseline.require_hash(locked/'lock.json', LOCK)
    lock = json.loads((locked/'lock.json').read_text())
    baseline.require_hash(locked/'records.csv', lock['records_sha256'])
    veto = set(lock['quarantined_members'])
    with (locked/'records.csv').open() as fp:
        for r in csv.DictReader(fp):
            veto.update((r['uid'], r['parent'], r['reduced_formula']))
    arms = data/'diverse65'
    baseline.require_hash(arms/'diverse_audit.json', ARMS)
    extra = json.loads((arms/'diverse_audit.json').read_text())
    radial = json.loads(baseline.load('radial_data_audit.json', diverse.RADIAL_SHA256))
    prior = json.loads(baseline.load(radial['prefix_manifest'], radial['prefix_sha256']))
    files = {}
    for head in ('matpes', 'omat24'):
        for name, folder, tag in (('million', 'loup-f-million/data', 'prefix'),
                                  ('targeted', 'loup-f-tensor/data/extra', 'extra')):
            files[f'{head}_{name}'] = (root/folder/head, prior[head], tag)
    files['omat24_radial'] = (root/'loup-f-radial-data/extra/omat24', radial['omat24'], 'extra')
    for arm in ('random', 'stratified'):
        files[arm] = (arms/arm/'omat24', extra[arm]['sha256'], '')
    for path, pins, tag in files.values():
        for ext in ('csv', 'xyz'):
            baseline.require_hash(path.with_suffix('.'+ext), pins[f'{tag}_{ext}_sha256' if tag else 'omat24.'+ext])
    return veto, {k: v[0] for k, v in files.items()}


@dataclass(slots=True)
class Record:
    block: str
    shard: str
    key: str
    uid: str
    parent: str
    formula: str
    stem: str
    source: str
    sites: int
    peak: float
    minimum: float
    vpa: float
    hydro: float
    maxstress: float
    deviator: float
    ln: tuple
    u_proxy: bool
    offset: int
    size: int
    sha: str

    @property
    def head(self):
        return 'matpes' if self.block.startswith('matpes') else 'omat24'

    @property
    def target(self):
        return any(s in TARGET for s in self.ln)

    def xyz(self):
        f = streams[self.block]
        f.seek(self.offset)
        raw = f.read(self.size)
        assert hashlib.sha256(raw).hexdigest() == self.sha
        return raw

    def identity(self):
        return dict(block=self.block, uid=self.uid, parent=self.parent, reduced_formula=self.formula,
                    source=self.source, stem=self.stem, sites=self.sites, min_A=self.minimum,
                    volume_per_site=self.vpa, peak_eVA=self.peak, trace_over_3=self.hydro,
                    max_abs_stress=self.maxstress, dev_frobenius=self.deviator,
                    u_proxy=int(self.u_proxy), shard=self.shard, key=self.key)


def writer(stack, path, columns):
    w = csv.DictWriter(stack.enter_context(path.open('w', newline='')), columns, lineterminator='\n')
    w.writeheader()
    return w


def metrics(block, group, m):
    peak, sigma, signed, frob, n = m.T
    hydro = abs(signed)
    row = dict(block=block, group=group, frames=len(m), atoms=int(n.sum()),
               stress_frobenius_sq=float(frob.sum()), trace_component_sq=float(3*signed@signed),
               high_tension=int((signed > .5).sum()), high_compression=int((signed < -.5).sum()))
    for key, a, thresholds in (('S', sigma, (.5, 1, 2)), ('abs_trace3', hydro, (.5, 1, 2)), ('F', peak, (10, 25, 50))):
        for t in thresholds:
            row[f'{key}_gt_{t}'] = int((a > t).sum())
        for q, x in zip(('p50', 'p95', 'p99', 'max'), np.quantile(a, [.5, .95, .99, 1]) if len(a) else [None]*4):
            row[f'{key}_{q}'] = x
    return row


def collect(tag, path, veto, seen, first_arm):
    rows, values, subset = [], [], defaultdict(list)
    shared = 0
    with path.with_suffix('.csv').open() as fp, path.with_suffix('.xyz').open('rb') as xyz:
        reader = csv.reader(fp)
        columns = next(reader)
        mic_col = columns.index('raw_mic_sha256')
        frame_col = columns.index('frame_sha256')
        assert columns[3:12] == 'uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom'.split()
        for i, row in enumerate(reader):
            _, shard, key, uid, pid, form, family, temp, n, peak, minimum, vpa = row[:12]
            assert all(x not in veto for x in (shard, uid, pid, form)) and int(row[0]) == i
            mic = bytes.fromhex(row[mic_col])
            # Alternatives are not concatenated. Prove common rows are the
            # same source ID and exact labeled frame rather than conflicting DFT.
            if tag == 'stratified' and mic in first_arm:
                assert first_arm.pop(mic) == (uid, row[frame_col])
                shared += 1
            else:
                assert mic not in seen, f'duplicate MIC fingerprint: {uid}'
                seen.add(mic)
                if tag == 'random':
                    first_arm[mic] = (uid, row[frame_col])
            offset = xyz.tell()
            n, peak = int(n), float(peak)
            assert int(xyz.readline()) == n
            header = xyz.readline()
            for _ in range(n):
                xyz.readline()
            s = tuple(map(float, header.split(b'stress="')[1].split(b'"')[0].split()))
            if len(s) == 6:
                hydro = sum(s[:3])/3
                sq = sum(x*x for x in s)+sum(x*x for x in s[3:])
            else:
                assert len(s) == 9
                hydro = (s[0]+s[4]+s[8])/3
                sq = sum(x*x for x in s)
            sigma = max(map(abs, s))
            values.append((peak, sigma, hydro, sq, n))
            ln = tuple(LN_RE.findall(form))
            if not ln:
                continue
            for a in TARGET:
                if a in ln:
                    subset[a].append(i)
            target = any(a in TARGET for a in ln)
            subset['Ce_Eu_Gd' if target else 'other_Ln'].append(i)
            sp = set(re.findall('[A-Z][a-z]?', form))
            u = bool(sp & {'O', 'F'} and sp & HUBBARD)
            if target:
                subset['target_U_proxy' if u else 'target_no_U_proxy'].append(i)
            if not target and len(ln) != 1:
                continue
            source = shard.split('/')[1] if shard.startswith('train/') else temp
            rows.append(Record(tag, shard, key, uid, pid, form, family.split(':')[0], source, n, peak,
                               float(minimum), float(vpa), hydro, sigma, math.sqrt(max(0, sq-3*hydro*hydro)),
                               ln, u, offset, xyz.tell()-offset, row[frame_col]))
        assert not xyz.read(1)
    vals = np.asarray(values)
    stats = [metrics(tag, 'all', vals)]
    for group in (*TARGET, 'Ce_Eu_Gd', 'other_Ln', 'target_U_proxy', 'target_no_U_proxy'):
        stats.append(metrics(tag, group, vals[subset[group]]))
    targets = [r for r in rows if r.target]
    return rows, stats, dict(frames=len(targets), parents=len({r.parent for r in targets}),
        formulas=len({r.formula for r in targets}), shared_with_random=shared)


def matched(rows, out):
    # Label-blind 1:1 draws without replacement: exact head, block, sampling
    # temperature/trajectory source, atom count, non-Ln composition and Ln
    # multiplicity. For OMat24 also require identical parent prototype stem;
    # MatPES has no such label, so require the same ensemble instead.
    strata = defaultdict(lambda: ([], []))
    for r in rows:
        # Restrict native probes to the common prefix: neither alternative
        # can enter checkpoint comparisons under the wrong TRAIN assignment.
        if r.block in ('random', 'stratified') or len(r.ln) != 1:
            continue
        form = tuple(sorted(re.findall(r'([A-Z][a-z]?)([0-9]+)', LN_RE.sub('Xx', r.formula))))
        strata[r.block, r.source, r.sites, form, r.stem][int(r.target)].append(r)
    rng = random.Random(SEED)
    slots = defaultdict(list)
    for control, target in strata.values():
        if not control or not target:
            continue
        rng.shuffle(control)
        rng.shuffle(target)
        for t, c in zip(target, control):
            slots[t.head].append((t, c))
    result = {}
    for head, pairs in slots.items():
        rng.shuffle(pairs)
        # One example per parent on both sides. Preserve all original frame
        # weights and labels.
        used = set()
        chosen = []
        for t, c in pairs:
            if t.parent in used or c.parent in used:
                continue
            used.update((t.parent, c.parent))
            chosen.append((t, c))
        result[head] = chosen
        with ExitStack() as stack:
            index = writer(stack, out/f'{head}_pairs.csv', ['frame', 'arm', *chosen[0][0].identity(), 'close_min_volume', 'delta_hydro', 'delta_peak'])
            files = [stack.enter_context((out/f'{head}_{name}.xyz').open('wb')) for name in ('target', 'control')]
            for i, (t, c) in enumerate(chosen):
                for name, r, fp in zip(('target', 'control'), (t, c), files):
                    fp.write(r.xyz())
                    index.writerow(dict(frame=i, arm=name, **r.identity(), close_min_volume=int(close(t, c)),
                                        delta_hydro=t.hydro-c.hydro, delta_peak=t.peak-c.peak))
    return result


def close(target, control):
    return abs(target.minimum-control.minimum) < .1 and abs(target.vpa/control.vpa-1) < .05


def decode(r):
    _, h, *a = r.xyz().splitlines()
    cell = np.fromstring(h.split(b'Lattice="')[1].split(b'"')[0], sep=' ').reshape(3, 3)
    energy = float(h.split(b' energy=')[1].split()[0])
    entries = [line.split() for line in a]
    symbols = tuple(row[0] for row in entries)
    fields = np.array([row[1:] for row in entries], float)
    s = np.fromstring(h.split(b'stress="')[1].split(b'"')[0], sep=' ')
    if len(s) == 6:
        s = s[[0,5,4,5,1,3,4,3,2]]
    return symbols, cell, fields[:, :3], energy, fields[:, 3:], s.reshape(3, 3)


def nearby(rows, out):
    # Conservative trapezoidal line-integral residual on close TRAIN siblings.
    # No permutation search: this checks only same-order, same-parent pairs.
    groups = defaultdict(dict)
    for r in rows:
        if r.target:
            groups[r.head, r.parent][r.uid] = r
    stats = defaultdict(lambda: Counter(near=0, abs_work_gt_10meV_per_atom=0))
    with ExitStack() as stack:
        w = writer(stack, out/'nearby.csv', 'head uid_a uid_b rms_A strain_norm delta_H delta_maxF work_residual_eV_per_atom'.split())
        for (head, _), group in groups.items():
            if len(group) < 2:
                continue
            records = [(r, *decode(r)) for r in group.values()]
            for (r, z, c, p, e, f, s), (q, zz, cc, pp, ee, ff, ss) in combinations(records, 2):
                a = stats[head]
                a['pairs'] += 1
                if z != zz:
                    continue
                a['same_order'] += 1
                if np.linalg.norm(cc-c) > .01*max(np.linalg.norm(c), np.linalg.norm(cc)):
                    continue
                mid = .5*(c+cc)
                strain = np.linalg.inv(mid) @ (cc-c)
                norm = float(np.linalg.norm(strain))
                if norm > .01:
                    continue
                shift = pp @ np.linalg.inv(cc) - p @ np.linalg.inv(c)
                dx = (shift-np.rint(shift)) @ mid
                dx -= dx.mean(axis=0)
                rms = float(np.sqrt((dx*dx).sum()/len(z)))
                if rms > .05:
                    continue
                dwork = .5*((s*abs(np.linalg.det(c))+ss*abs(np.linalg.det(cc)))*strain).sum()-.5*((f+ff)*dx).sum()
                residual = abs(float(ee-e-dwork))/len(z)
                force = float(np.linalg.norm(ff-f, axis=1).max())
                a['near'] += 1
                a['abs_work_gt_10meV_per_atom'] += residual > .01
                a['max_work_eV_per_atom'] = max(a['max_work_eV_per_atom'], residual)
                a['max_delta_F'] = max(a['max_delta_F'], force)
                w.writerow(dict(head=head, uid_a=r.uid, uid_b=q.uid, rms_A=rms, strain_norm=norm,
                                delta_H=q.hydro-r.hydro, delta_maxF=force, work_residual_eV_per_atom=residual))
    return stats


def provenance_batch(item):
    shard, rows = item
    modern = shard.startswith('train/')
    path = (data/'official' if modern else root/'loup-f-balance/data/raw')/shard
    assert (modern and shard in {diverse.member(s) for s in diverse.SOURCES}) or shard in legacy
    result = []
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
        for r, cohort in rows:
            raw = orjson.loads(zlib.decompress(txn.get(r.key.encode())))
            meta = raw['data']
            assert meta['sid'] == r.uid and meta['parent_id'].split('_')[0] == r.parent
            assert meta['calc_id'] == (r.source if modern else f'rattled-{r.source}-subsampled')
            def values(name):
                v = raw[name]
                if modern:
                    dims, _, flat = v['__ndarray__']
                    return np.array(flat).reshape(dims)
                return np.array(v)
            z = values('numbers')
            st = values('stress')
            force = values('forces')
            assert abs(float(st[:3].mean())-r.hydro) < 1e-10 and abs(np.abs(st).max()-r.maxstress) < 1e-10
            assert abs(np.linalg.norm(force, axis=1).max()-r.peak) < 1e-8
            if 'initial_magmoms' in raw:
                moments = values('initial_magmoms')
                spins = moments[np.isin(z, (58,63,64)) if r.target else (z >= 57) & (z <= 71)]
                maximum = float(np.abs(spins).max())
                mixed = bool((spins > .5).any() and (spins < -.5).any())
                n_spins = len(spins)
            else:
                maximum = mixed = n_spins = None
            result.append(dict(**r.identity(), cohort=cohort, calculator=raw.get('calculator'),
                parameters=json.dumps(raw.get('calculator_parameters'), sort_keys=True),
                field_names=' '.join(sorted(raw)), data_fields=' '.join(sorted(meta)),
                correction_warnings=len(meta.get('correction_warnings') or []),
                initial_present=int('initial_magmoms' in raw), n_spins=n_spins, max_abs_initial=maximum,
                mixed_initial=mixed))
    return result


def provenance(rows, pairs, out):
    # All common-prefix pairs, all severe targets and a bounded random
    # comparison sample stratified by block and element. Count each UID
    # only once in the severity census even if shared across diverse arms.
    groups, selected, matched_arm = defaultdict(list), {}, {}
    for pair in pairs:
        for r, arm in zip(pair, ('target', 'control')):
            selected[r.uid] = r
            matched_arm[r.uid] = arm
    for r in rows:
        if r.head != 'omat24' or not r.target:
            continue
        if r.maxstress > .5 or r.peak > 50:
            selected[r.uid] = r
        elif r.uid not in matched_arm:
            for x in r.ln:
                if x in TARGET:
                    groups[r.block, x].append(r)
    rng = random.Random(SEED)
    for subset in groups.values():
        for r in rng.sample(subset, min(len(subset), 64)):
            selected[r.uid] = r
    shards = defaultdict(list)
    for r in selected.values():
        shards[r.shard].append((r, matched_arm.get(r.uid, 'unpaired')))
    stats, fields, data_fields = defaultdict(Counter), set(), set()
    with get_context('fork').Pool(8) as pool, ExitStack() as stack:
        w = None
        for batch in pool.imap(provenance_batch, shards.items()):
            for r in batch:
                if w is None:
                    w = writer(stack, out/'provenance.csv', list(r))
                w.writerow(r)
                fields.update(r['field_names'].split())
                data_fields.update(r['data_fields'].split())
                source = '251210' if r['shard'].startswith('train/') else '241018'
                risk = 'severe' if r['max_abs_stress'] > .5 or r['peak_eVA'] > 50 else 'comparison'
                if r['cohort'] == 'control':
                    risk = 'control'
                c = stats[source+'_'+risk]
                c['checked'] += 1
                c['unknown_empty'] += r['calculator'] == 'unknown' and r['parameters'] == '{}'
                c['initial_present'] += r['initial_present']
                c['initial_ge_0p5'] += (r['max_abs_initial'] or 0.) >= .5
                c['multi_spin'] += (r['n_spins'] or 0) >= 2
                c['initial_mixed'] += bool(r['mixed_initial'])
                c['U_proxy'] += r['u_proxy']
    return dict(by_group=stats, fields=sorted(fields), data_fields=sorted(data_fields))


def run(out):
    global streams, legacy
    veto, blocks = inputs(root, data)
    src = json.loads(baseline.load('million_sources.json', baseline.SOURCE_SHA256))['omat24']
    legacy = {r['shard'] for r in csv.DictReader(baseline.load(src['member_index'], src['index_sha256']).splitlines()) if r['split'] == 'train'}
    rows, stats, seen, first_arm, coverage = [], [], set(), {}, {}
    for tag, path in blocks.items():
        group, summary, count = collect(tag, path, veto, seen, first_arm)
        rows.extend(group)
        stats.extend(summary)
        coverage[tag] = count
        print(tag, count, flush=True)
    unique = len(seen)
    del seen, first_arm
    with ExitStack() as stack:
        streams = {tag: stack.enter_context(p.with_suffix('.xyz').open('rb')) for tag, p in blocks.items()}
        w = writer(stack, out/'coverage.csv', list(stats[0]))
        w.writerows(stats)
        tails = writer(stack, out/'target_tail.csv', list(rows[0].identity()))
        for r in rows:
            if r.target and (r.maxstress > .5 or r.peak > 25):
                tails.writerow(r.identity())
        pairs = matched(rows, out)
        paired = {}
        for head, group in pairs.items():
            paired[head] = {}
            for prefix, subset in (('', group), ('close_', [pair for pair in group if close(*pair)])):
                for idx, name in enumerate(('target','control')):
                    sample = [pair[idx] for pair in subset]
                    m = np.array([(r.peak, r.maxstress, r.hydro, 3*r.hydro*r.hydro+r.deviator**2, r.sites)
                                  for r in sample]).reshape(-1, 5)
                    paired[head][prefix+name] = metrics(head, prefix+name, m)
        near = nearby(rows, out)
    print('nearby', near, flush=True)
    prov = provenance(rows, pairs['omat24'], out)
    report = dict(locked_veto_sha256=LOCK, diverse_source_sha256=ARMS, radial_source_sha256=diverse.RADIAL_SHA256,
                  seed=SEED, target_coverage=coverage, unique_train_mic=unique, matched_train=paired,
                  nearby=near, provenance=prov, outputs={p.name:digest(p) for p in out.iterdir()},
                  caution='TRAIN labels only. Stress is ASE eV/A^3; hydro is trace/3, positive in tension. Not SCF or magnetic-state certification. Paired probes are training data; no labels altered.')
    (out/'audit.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
    print('audit SHA256', digest(out/'audit.json'))


def main():
    global root, data
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-root','data','outdir'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    root, data = args.cache_root.resolve(strict=True), args.data.resolve(strict=True)
    dest = args.outdir.resolve()
    if not __debug__ or dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Enable assertions and choose a fresh directory outside the repository')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'publish'
        out.mkdir()
        run(out)
        out.rename(dest)


if __name__ == '__main__':
    main()
