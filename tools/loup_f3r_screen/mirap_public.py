# SPDX-License-Identifier: GPL-2.0-only
"""Private, inference-only MIRAP-S/M parity fixtures. See mirap_public.md.

Wu et al., https://arxiv.org/abs/2612.16718. Format and folded arrays:
https://github.com/mushroomfire/mirap/blob/9b81c2d8af5326608e497a0806b9d60fa9388264/docs/reference/model-file.md
https://github.com/mushroomfire/mirap/blob/9b81c2d8af5326608e497a0806b9d60fa9388264/docs/reference/export.md
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mdapy
from mdapy.calculators import MIRAP
import numpy as np

RELEASE = 'https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/'
SHA = {'S': 'f1d50254711f09ad85151511e3ca12ff876eb2ac1083f048818dc2cfae15d09e',
       'M': '6aea5271596cdab093ead5ac9ce736cb0190331c82c33406ae1de156b44ae72a'}


def cases():
    # Rows are lattice vectors and Cartesian positions in angstroms. A deliberately
    # skew cell: periodic self images, off-diagonal stresses, non-axial neighbours.
    box = np.array([[4.31, .12, -.08], [.24, 4.65, .21], [-.17, .03, 5.51]])
    yield 'self', ['Fe'], box, np.array([[.91, .82, .71]])
    xyz = np.array([[.47, .55, .91], [1.32, 2.64, .48], [2.91, 1.22, 1.14],
                    [3.41, 2.98, 3.64], [1.94, .72, 4.02]])
    names = ['Sr', 'O', 'Ti', 'O', 'O']
    yield 'mixed', names, box, xyz
    order = [2, 0, 4, 3, 1]
    yield 'permuted', [names[i] for i in order], box, xyz[order]
    yield 'replicated', names * 2, np.diag([2, 1, 1]) @ box, np.vstack((xyz, xyz + box[0]))
    yield 'alloy', ['Ni', 'Fe', 'Ni', 'Cr', 'Cu'], box, xyz
    wide = 15 * np.eye(3)
    yield 'compressed', ['Si', 'O', 'N'], wide, np.array([[2., 2., 2.], [2.72, 2.36, 2.3], [3.04, 4., 1.75]])
    for rc in (5, 6):
        for offset in (-.001, 0., .001):
            yield f'cut{rc}_{offset:+.3f}', ['Na', 'Cl'], wide, np.array([[2., 2., 2.], [2 + rc + offset, 2., 2.]])


def read_folded(path, species, tier):
    """Only these immutable text releases, not a generic checkpoint reader."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[tier]:
        raise ValueError(f'not the pinned MIRAP-{tier} text archive')
    dim, hidden = (393, 256) if tier == 'M' else (119, 128)
    with lzma.open(path, 'rt', encoding='ascii') as stream:
        def row(prefix='', *shape):
            line = next(stream)
            if not line.startswith(prefix):
                raise ValueError(f'expected {prefix}')
            return np.fromstring(line[len(prefix):], sep=' ').reshape(shape or (-1,))

        next(stream)  # mirap 4; all literal header/feature rows are covered by SHA
        types = next(stream).split()[2:]
        keep = [types.index(s) for s in species]
        next(stream)  # cutoff
        next(stream)  # basis
        widths = list(map(int, next(stream).split()[2:]))
        coef = []
        for key, width in zip(('coef_rad ', 'coef_ang '), widths[:2]):
            table = row(key, 89, 89, 9, width)
            if np.any(table != table[0]):
                raise ValueError('not sender-only FiLM')
            coef.append(table[0, keep])
        mix = [row(f'mix {l} {w} ', w*w) for l, w in enumerate(widths[1:], 1)]
        ranks = (4, 4, 2, 2) if tier == 'M' else (2, 2, 1)
        probe = [row(f'probe {l} {widths[l]} {k} ', widths[l]*k) for l, k in enumerate(ranks, 1)]
        # Do not import the author's Gaunt program: check our own full descriptor.
        for line in stream:
            if line.strip() == f'descriptor {dim}':
                break
        stats = np.stack((row('q_mean ', dim), row('q_inv_std ', dim)))
        next(stream)  # experts 8 2 0 1
        next(stream)  # fitting 2 hidden hidden
        n = len(keep)
        # One-hot embeddings recover every folded type bias exactly on this
        # vocabulary. Never infer a trainable embedding or FiLM factorisation.
        w1 = np.zeros((8, dim+32, hidden))
        for w in w1:
            w[:dim] = row('', dim, hidden)
            w[dim:dim+n] = row('', 89, hidden)[keep]
        w2 = np.empty((8, hidden, hidden))
        b2 = np.empty((8, hidden))
        for w, b in zip(w2, b2):
            w[:] = row('', hidden, hidden)
            b[:] = row('', hidden)
        wout, e0 = row('', 89, hidden)[keep], row('', 89)[keep]
        linear = row('linear ', 89, dim)[keep]
        gate = row('gate 16 32 ')
        gate_emb, g1, a1, g2, a2 = np.split(gate, [89*16, 89*16+512, 89*16+544, 89*16+800])
        zbl = row('zbl ', 89, 89, 12)[np.ix_(keep, keep)]
    # Native FitLayout stores each M matrix as two consecutive 128-column
    # slabs. The one-slab S layout is byte-identical to the original export.
    def slabs(w):
        return w.reshape(8, w.shape[1], hidden//128, 128).swapaxes(1, 2)

    fit = (np.eye(n, 32), gate_emb.reshape(89, 16)[keep], g1.reshape(16, 32), a1,
           g2.reshape(32, 8), a2, slabs(w1), np.zeros((8, hidden)), slabs(w2), b2, wout, linear)
    return e0, stats, np.concatenate(coef, axis=2), np.concatenate(mix + probe), fit, zbl


def check_import(sp, q, box, xyz, e0, fit, zbl):
    """Isolate packing from descriptor errors using MDAPY's scaled features."""
    def silu(x):
        return x / (1 + np.exp(-x))

    emb, gate, g1, a1, g2, a2, w1, b1, w2, b2, out, linear = fit
    logits = silu(gate[sp].mean(axis=0) @ g1 + a1) @ g2 + a2
    alpha = np.exp(logits - logits.max())
    alpha /= alpha.sum()
    h = np.column_stack((q, emb[sp]))
    for w, b in ((w1, b1), (w2, b2)):
        projected = h @ np.tensordot(alpha, w, axes=1)
        h = silu(projected.swapaxes(0, 1).reshape(len(sp), -1) + alpha @ b)
    energy = e0[sp].sum() + (h * out[sp]).sum() + (q * linear[sp]).sum()
    # These synthetic cells are wider than twice every ZBL window. Only one
    # image can contribute per unordered pair, including the compressed case.
    i, j = np.triu_indices(len(sp), 1)
    delta = (xyz[i] - xyz[j]) @ np.linalg.inv(box)
    r = np.linalg.norm((delta - np.rint(delta)) @ box, axis=1)
    p = zbl[sp[i], sp[j]]
    tau = np.clip((r - p[:, 2]) / (p[:, 3] - p[:, 2]), 0, 1)
    screen = (p[:, 4::2] * np.exp(-p[:, 5::2] * (p[:, 1]*r)[:, None])).sum(axis=1)
    return energy + (p[:, 0] / r * screen * .5 * (1 + np.cos(np.pi*tau))).sum(), alpha


def values(x):
    return ' '.join(format(v, '.17g') for v in x.flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private_dir', type=Path)
    parser.add_argument('tier', nargs='?', choices=SHA, default='S')
    args = parser.parse_args()
    root, tier = args.private_dir, args.tier
    if mdapy.__version__ != '2.3.0':
        raise ValueError('use the pinned MDAPY 2.3.0 CPU wheel')
    path = root / f'mirap-{tier.lower()}-omat.txt.xz'
    frames = list(cases())
    species = list(dict.fromkeys(s for _, names, _, _ in frames for s in names))
    e0, stats, coef, desc, fit, zbl = read_folded(path, species, tier)
    model = MIRAP(path, device='cpu')
    receipt = dict(url=RELEASE + path.name, sha256=SHA[tier], mdapy=mdapy.__version__, numpy=np.__version__,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   species=species, cases=[])
    gates = []
    with (root / 'probes.xyz').open('w') as ext, (root / 'descriptors.tsv').open('w') as table:
        for label, names, box, xyz in frames:
            system = mdapy.System(xyz, box, elements=names)
            result = model.compute(system, ('energy', 'forces', 'virial'))
            q = model.descriptors(system)
            sp = np.array([species.index(s) for s in names])
            energy, alpha = check_import(sp, q, box, xyz, e0, fit, zbl)
            if tier == 'M':
                gates.append(alpha)
            np.testing.assert_allclose(energy, result.energy, atol=1e-9, rtol=1e-11, equal_nan=False)
            stress = -result.virial / np.linalg.det(box)  # MDAPY W > 0 in compression; ASE opposite
            np.testing.assert_allclose(result.forces.sum(axis=0), 0., atol=1e-10)
            np.testing.assert_allclose(stress, stress.T, atol=1e-12, equal_nan=False)
            print(len(names), file=ext)
            print(f'Lattice="{values(box)}" Properties=species:S:1:pos:R:3:forces:R:3 '
                  f'energy={result.energy:.17g} stress="{values(stress)}" pbc="T T T" case={label}', file=ext)
            for name, pos, force in zip(names, xyz, result.forces, strict=True):
                print(name, values(pos), values(force), file=ext)
            np.savetxt(table, q, fmt='%.17g', delimiter='\t')
            receipt['cases'].append(dict(name=label, atoms=len(names), import_abs_eV=abs(energy-result.energy)))
    with (root / 'folded.bin').open('wb') as out:
        for block in (e0, stats, coef, desc, *fit):
            np.asarray(block, dtype='<f8').tofile(out)
    files = ['probes.xyz', 'descriptors.tsv', 'folded.bin']
    if tier == 'M':
        np.savetxt(root / 'alpha.tsv', gates, fmt='%.17g', delimiter='\t')
        files.append('alpha.tsv')
    receipt['files'] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    (root / 'public.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
