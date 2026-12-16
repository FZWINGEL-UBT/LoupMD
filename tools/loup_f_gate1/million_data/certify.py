"""Reopen final XYZ and provenance, check every frame and seal the split."""

import csv
import json
import pickle
import sys
from collections import Counter
from hashlib import sha256
from itertools import combinations, islice
from multiprocessing import get_context
from pathlib import Path

import ase
import lmdb
import numpy as np
import orjson
import pyarrow
from boundary import formula, frames, heads, identity, sym
from census import prefix, root, sha, sources
from geometry import decode, geometry


def blocks(head):
    with open(head + ".csv") as f:
        data = zip(csv.DictReader(f), frames(Path(head + ".partial")), strict=True)
        n = 0
        while chunk := list(islice(data, 2000)):
            yield head, n, chunk
            n += len(chunk)


def check(job):
    head, start, chunk = job
    stats = Counter()
    elements = Counter()
    pairs = Counter()
    temperatures = Counter()
    sizes = Counter()
    records = []
    family = Counter()
    minimum = 1.0e10
    maxf = 0.0
    maxs = 0.0
    krf = []
    for i, (r, frame) in enumerate(chunk, start):
        n, h, a = frame
        shard = r["shard"]
        uid, parent = identity(h)
        assert int(r["frame"]) == i and uid == r["uid"] and parent == r["parent"]
        assert sha256(n + h + b"".join(a)).hexdigest() == r["frame_sha256"]
        z, c, pos, f, e, s = decode(frame)
        assert len(z) == int(r["sites"])
        assert vocab.issuperset(z) and 2 <= len(z) <= 64
        form = formula(bytes(sorted(z)))
        assert form == r["reduced_formula"]
        assert uid not in blocked[0] and parent not in blocked[1] and form not in blocked[2]
        hashes, dist, nonh, vpa, recip, _ = geometry(z, c, pos)
        assert veto.isdisjoint(hashes)
        assert abs(float(r["min_A"]) - dist) < 2e-8
        peak = np.linalg.norm(f, axis=1).max()
        stress = np.abs(s).max()
        assert abs(float(r["peak_eVA"]) - peak) < 1e-8 and peak <= 150
        if head == "matpes":
            assert shard == "train.parquet" and b"functional=PBE split=train" in h and len(s) == 6
            assert dist >= 0.70 and vpa >= 2 and abs(e) / len(z) <= 50
            if i >= len(base[0]):
                assert stress <= 1 and recip <= 1 and np.abs(f).max() <= 25
        else:
            assert (
                sources[shard]["split"] == "train"
                and len(s) == 9
                and r["temperature_K"] == str(sources[shard]["sampling_K"])
            )
            assert (
                dist >= 0.75
                and 3 <= vpa <= 120
                and -30 <= e / len(z) <= 5
                and stress <= 2
                and recip <= 1
            )
            assert np.array_equal(s.reshape(3, 3), s.reshape(3, 3).T)
            if i >= len(base[1]):
                assert peak <= 50
        weight = float(r["weight"] or "1")
        assert 0 < weight <= 1
        stats["frames"] += 1
        stats["atoms"] += len(z)
        stats["peak_ge_5"] += int(peak >= 5)
        stats["peak_gt_50"] += int(peak > 50)
        stats["weighted_below_one"] += int(weight < 1)
        stats["subangstrom"] += int(dist < 1.0)
        stats["nonH_subangstrom"] += int(nonh < 1.0)
        stats["stress_gt_1"] += int(stress > 1.0)
        stats["reciprocal_gt_1"] += int(recip > 1)
        minimum = min(minimum, dist)
        maxf = max(maxf, peak)
        maxs = max(maxs, stress)
        if 36 in z and 9 in z:
            krf.append([i, uid, form, r["temperature_K"]])
        system = tuple(sorted(set(z)))
        elements.update(sym[x] for x in system)
        pairs.update(combinations(system, 2))
        sizes[len(z)] += 1
        temperatures[r["temperature_K"] or "static"] += 1
        family[r["family"].split(":")[0]] += 1
        records.append((uid, parent, form, bytes(system), hashes))
    return stats, elements, pairs, temperatures, sizes, family, records, minimum, maxf, maxs, krf


if __name__ == "__main__":
    assert __debug__ and not Path("lock.sha256").exists()
    with open("tmp/boundary.pkl", "rb") as f:
        base, hold, blocked, vocab = pickle.load(f)
    with open("tmp/eval.pkl", "rb") as f:
        veto = {k for group in pickle.load(f).values() for hashes in group for k in hashes}
    selection = json.loads(Path("selection.json").read_text())
    audit = {}
    all_ids = set()
    all_parents = set()
    all_forms = set()
    all_systems = set()
    all_pairs = Counter()
    geoms = set()
    prior_sets = [{r[j] for b in base for r in b} for j in range(3)]
    for idx, head in enumerate(heads):
        ids = set()
        parents = Counter()
        forms = Counter()
        systems = set()
        contacts = []
        totals = [Counter() for _ in range(6)]
        mine = 1.0e10
        peak = stress = 0.0
        with get_context("fork").Pool(18) as pool:
            for result in pool.imap(check, blocks(head)):
                for counts, c in zip(totals, result[:6]):
                    counts.update(c)
                for uid, pid, form, system, hashes in result[6]:
                    assert uid not in ids and uid not in all_ids and geoms.isdisjoint(hashes)
                    ids.add(uid)
                    parents[pid] += 1
                    forms[form] += 1
                    systems.add(system)
                    geoms.update(hashes)
                mine = min(mine, result[7])
                peak = max(peak, result[8])
                stress = max(stress, result[9])
                contacts.extend(result[10])
        stats, els, pairs, temps, sizes, family = totals
        assert len(ids) == selection["counts"][head]
        all_ids.update(ids)
        all_parents.update(parents)
        all_forms.update(forms)
        all_systems.update(systems)
        all_pairs.update(pairs)
        path = Path(head + ".partial")
        with path.open("rb") as f:
            assert sha256(f.read(prefix[idx].stat().st_size)).hexdigest() == sha(prefix[idx])
        audit[head] = dict(
            xyz_sha256=sha(path),
            csv_sha256=sha(Path(head + ".csv")),
            bytes=path.stat().st_size,
            prefix_byte_identical_frames=len(base[idx]),
            prefix_sha256=sha(prefix[idx]),
            elements=len(els),
            frames_by_element=els,
            pairs_distinct_hetero=len(pairs),
            systems=len(systems),
            families_or_prototype_stems=len(family),
            temperature_K=temps,
            sites=sizes,
            parents=len(parents),
            max_frames_per_parent=max(parents.values()),
            parent_multiplicity=Counter(parents.values()),
            reduced_formulas=len(forms),
            max_frames_per_formula=max(forms.values()),
            novel_formulas_vs_joint_prefix=len(forms.keys() - prior_sets[2]),
            min_distance_A=float(mine),
            max_atom_force_eVA=float(peak),
            max_stress_component_eVA3=float(stress),
            Kr_F=contacts,
            **stats,
        )
        print(
            head,
            audit[head]["xyz_sha256"],
            stats,
            len(els),
            len(parents),
            len(forms),
            len(systems),
            len(family),
            len(contacts),
        )
    assert (
        len(all_ids) == selection["total"]
        and len(all_parents) == selection["parents"]
        and len(all_forms) == selection["formulas"]
    )
    evaluation = {}
    for (group, head), rows in hold.items():
        u, p, f = [{r[i] for r in rows} for i in range(3)]
        assert (
            all_ids.isdisjoint(u)
            and all_parents.isdisjoint(p)
            and f - all_forms == f - prior_sets[2]
        )
        evaluation[group + "/" + head] = dict(
            frames=len(rows),
            parents=len(p),
            reduced_formulas=len(f),
            uid_overlap=0,
            parent_overlap=0,
            geometry_overlap=0,
            previously_novel_formulas=len(f - prior_sets[2]),
            still_novel_formulas=len(f - all_forms),
            still_novel_frames=sum(r[2] not in all_forms for r in rows),
            previously_seen_formulas=len(f & prior_sets[2]),
            seen_formulas=len(f & all_forms),
        )
    assert evaluation["long120/omat24"]["still_novel_formulas"] == 3072
    for p, d in json.loads(Path("inputs.json").read_text()).items():
        assert sha(root / p) == d
    audit.update(
        evaluation=evaluation,
        geometry="Raw and serialized TRAIN vs frozen evaluation XYZ. Any match vetoes: sorted species-labelled exact triclinic MIC distances + volume at 1e-6; or sorted wrapped fractional / Cartesian coordinates + cell at 1e-4. UIDs unique. Zero collisions.",
        joint=dict(
            frames=len(all_ids),
            atoms=sum(audit[h]["atoms"] for h in heads),
            parents=len(all_parents),
            reduced_formulas=len(all_forms),
            systems=len(all_systems),
            elements=len(vocab),
            hetero_pairs=len(all_pairs),
            unique_geometry=len(all_ids),
            prefix_formulas=len(prior_sets[2]),
            novel_formulas=len(all_forms - prior_sets[2]),
        ),
        runtime=dict(
            python=sys.version,
            numpy=np.__version__,
            ase=ase.__version__,
            lmdb=lmdb.__version__,
            orjson=orjson.__version__,
            pyarrow=pyarrow.__version__,
        ),
    )
    print(audit["joint"], evaluation["long120/omat24"], evaluation["long120/matpes"])
    Path("audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    with Path("pairs.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a", "b", "joint_training_frames"])
        w.writerows((sym[a], sym[b], n) for (a, b), n in sorted(all_pairs.items()))
    for head in heads:
        Path(head + ".partial").rename(head + ".xyz")
    files = sorted(
        p
        for p in Path(".").iterdir()
        if p.suffix in (".xyz", ".json", ".csv", ".py", ".sh", ".cpp")
    )
    for p in files:
        p.chmod(0o444)
    lock = Path("lock.sha256")
    lock.write_text("".join(f"{sha(p)}  {p}\n" for p in files))
    lock.chmod(0o444)
    print("lock", sha(lock))
