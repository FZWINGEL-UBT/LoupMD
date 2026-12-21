# SPDX-License-Identifier: GPL-2.0-only
"""Read V49 checkpoints and native TRAIN traces without CUDA or model inference."""
import hashlib
import math
import re
import struct

import numpy as np

import ceiling as c
from ceiling import require


N = 16384
BATCH = 128
ARMS = 'ABCDEFGH'
TAG_BASE = 0x46340100


def groups(arm, s, h):
    """Independent offsets in f4_base.cuh Layout::make order; omit structural zeros."""
    bridge = arm != 'A'
    context = 24 if arm in 'EFGH' else 8
    channels = 8 if not bridge else 32 if arm in 'CDFH' else 36
    sizes = dict(emb=s*48, priorW=31*48, left=48*16, right=48*16, base=24*channels,
                 mode=16*24*channels, wx=128*128, we=48*128, b1=h*128,
                 wc=128*context if bridge else 0, bc=context if bridge else 0,
                 wh=128*128, wy=128*128 if bridge else 0, b2=128, read1=h*128,
                 read2=h*128, shift=h*s, qgain=(32 if arm == 'G' else 24) if bridge else 0)
    offset = 0
    for name, size in sizes.items():
        if size:
            if name in ('b1', 'read1', 'read2', 'shift') and h > 1:
                for i in range(h):
                    yield f'{name}_{i}', slice(offset+i*(size//h), offset+(i+1)*(size//h))
            else:
                yield name, slice(offset, offset+size)
        offset += size


def model(path, arm, species, heads):
    require(arm in tuple(ARMS), 'Unknown F4 architecture')
    v = ARMS.index(arm)+1
    with path.open('rb') as f:
        require(f.read(16) == struct.pack('<8sII', b'LOUPFV49', 49, 2648), 'Not V49')
        cfg = f.read(2648)
        s, h = struct.unpack_from('<ii', cfg)
        require(0 < s <= 89 and h == len(heads), 'Wrong vocabulary size')
        z = list(struct.unpack_from(f'<{s}i', cfg, 8))
        require(len(set(z)) == s and 1 <= min(z) <= max(z) <= 89 and
                (species is None or z == species), 'Changed species')
        require(struct.unpack_from('<iI', cfg, 2640) == (v, TAG_BASE+v), 'Wrong V49 variant or spline revision')
        require(struct.unpack_from('<i', cfg, 720) == (8,) and struct.unpack_from('<i', cfg, 728) == (0,) and
                struct.unpack_from('<i', cfg, 740) == (0,) and struct.unpack_from('<i', cfg, 748) == (4,) and
                struct.unpack_from('<dd', cfg, 752) == (6., 6.) and struct.unpack_from('<ii', cfg, 800) == (2, 128) and
                all(struct.unpack_from('<i', cfg, k) == (0,) for k in range(2584, 2633, 8)), 'Wrong variant, core or geometry')
        require(f.read(4) == struct.pack('<I', h), 'Wrong checkpoint head count')
        for name in heads:
            expected = struct.pack(f'<I{len(name)}sd', len(name), name.encode('ascii'), 1.)
            require(f.read(len(expected)) == expected, 'Changed source order or weight')
        require(f.read(4) == struct.pack('<I', h*s), 'Wrong E0 width')
        e0 = f.read(8*h*s)
        require(np.isfinite(np.frombuffer(e0, '<f8')).all(), 'Nonfinite E0')
        width, = struct.unpack('<I', f.read(4))
        blocks = dict(groups(arm, s, h))
        require(width == max(r.stop for r in blocks.values()) and path.stat().st_size == f.tell()+16*width,
                'Wrong V49 payload length')
        weights = np.memmap(path, mode='r', dtype='<f8', offset=f.tell(), shape=(2, width))
    require(np.isfinite(weights).all(), 'Nonfinite V49 state')
    header = dict(config=hashlib.sha256(cfg).hexdigest(), e0=hashlib.sha256(e0).hexdigest(), stats=None, width=width)
    return header, weights, blocks


def states(folder, arm, species, e0, *, mixed=False, resume=None, epoch=32):
    heads = ('matpes', 'omat24') if mixed else ('omat24',)
    initial = folder/'epoch-0.loupf'
    header, w, blocks = model(initial, arm, species, heads)
    if resume:
        require(c.sha(initial) == c.sha(resume), 'Resume did not preserve live and EMA state')
    else:
        require(np.array_equal(w[0], w[1]), 'Not a fresh EMA')
    if not mixed:
        require(header['e0'] == e0, 'V42 E0 changed')
    terminal = folder/f'epoch-{epoch}.loupf'
    require(c.sha(terminal) == c.sha(folder/'final.loupf'), 'Nonterminal checkpoint')
    end, trained, _ = model(terminal, arm, species, heads)
    require(end == header, 'Metadata or reference changed during training')
    movement = {name: [int(np.count_nonzero(a[r] != b[r])) for a, b in zip(w, trained)]
                for name, r in blocks.items()}
    require(all(min(counts) > 0 for counts in movement.values()), f'Inactive live/EMA block: {movement}')
    return header, movement


def permutation(n):
    """First seed-42 TRAIN permutation; use its prefix for the unscored smoke only."""
    ids = list(range(n))
    state = 42 + 777
    mask = (1 << 64)-1
    for i in range(n-1, 0, -1):
        state = (state + 0x9e3779b97f4a7c15) & mask
        z = ((state ^ (state >> 30))*0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27))*0x94d049bb133111eb) & mask
        j = (z ^ (z >> 31)) % (i+1)
        ids[i], ids[j] = ids[j], ids[i]
    return ids


def marker(text, arm):
    require(re.findall(r'^\[S1\] F4=Cavity-v3 variant=(\w+)', text, re.M) == [arm], 'Wrong native path')
    require('train=' in text and ' test=0' in text and '[Checkpoint] Saved final.loupf [OK]' in text,
            'Incomplete native fit')


def smoke_work(text, arm, plan):
    """QA audit only: never parse, rank, or publish the trainer's descriptive TRAIN metrics."""
    marker(text, arm)
    steps = plan['updates']
    require(f"train={plan['pool']} valid=0 test=0" in text and 'Valid Head[' not in text and
            '[SOAP] centered projected variance' in text and
            '[Schedule] seed=42 draw_seed=42 active_caution=0' in text and
            f'[Budget] pair_context=0 message_pass=0 epoch_samples={steps*BATCH} updates={steps}' in text and
            c.fields(text, 'Recipe') == [{k: str(v) for k, v in c.recipe('C').items()}], 'Wrong smoke inputs')
    require(c.fields(text, 'Draw') == [dict(epoch='1', hash=plan['draw'])] and
            c.fields(text, 'Snapshot') == [dict(epoch=str(i), updates=str(i*steps), path=f'epoch-{i}.loupf')
                                           for i in (0, 1)], 'Wrong draw or snapshot')
    work, = c.fields(text, 'Work')
    soap, = c.fields(text, 'SOAP-Audit')
    loss, = re.findall(r'\[Epoch\s+1\] loss=(\S+)', text)
    require(int(soap['epoch']) == int(work['epoch']) == 1 and int(soap['total_blocks']) > 0 and
            int(soap['guarded']) == int(soap['excess_blocks']) == 0 and 0 <= float(loss) < math.inf and
            int(work['updates']) == steps and int(work['structures']) == steps*BATCH and
            int(work['atoms']) == plan['atoms'] and int(work['s1_edges']) > 0 and
            int(work['s2_edges']) == int(work['tail_edges']) == 0 and 0 < float(work['train_s']) < math.inf,
            'Wrong work, nonfinite loss or failed blocked SOAP')
    return {k: (float(v) if k == 'train_s' else int(v)) for k, v in work.items()}


def full_work(text, arm, seed, ref, order):
    marker(text, arm)
    curve = c.curves(text, N, seed, 'F4'+arm, 'C', 226690, order)
    for actual, expected in zip(curve, ref, strict=True):
        require(all(actual[k] == expected[k] for k in ('epoch', 'updates', 'structures', 'atoms',
                    's1_edges', 's2_edges', 'tail_edges')), 'Different exposure from signed F-C')
    return curve
