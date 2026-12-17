#!/usr/bin/env python3
"""Bounded, TRAIN-only OMat24 growth after lock_diverse's frozen ranges.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771 (CC BY 4.0).
Read compressed prefixes from the official 241018 release. Save only complete
new trajectory LMDBs, never the independent or previously probed members.
Each family is independently resumable with the same ETag and byte budget.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from lock_diverse import BASE, MEMBERS, PROBES

# Pinned against independent/fresh/*.hdr; multipart ETags are validators,
# not cryptographic hashes. Record per-member SHA-256 separately.
SOURCES = {
    'aimd-from-PBE-1000-npt': (26970781102, 'c0067c17e1a53dedc5bc1509e3ac8907-3216'),
    'aimd-from-PBE-1000-nvt': (25589453539, '7a9556863edffd6dd1b343261fae51af-3051'),
    'aimd-from-PBE-3000-npt': (26570271063, 'fbfcc0f2e88f5259c0792f339311e970-3168'),
    'aimd-from-PBE-3000-nvt': (34353907932, '2f64830509bbf92703a9e5c392f9316a-4096'),
    'rattled-relax': (12133658771, '05bbea2df8557c158293cc91fa056372-1447'),
}


def reserved(source):
    names = {f'{source}/db_{i}.aselmdb' for i in MEMBERS[source]}
    names.update(p for p in PROBES if p.startswith(source+'/'))
    return names


def verify(folder, source, manifest):
    banned = reserved(source)
    if not manifest['members']:
        raise ValueError(f'empty release: {source}')
    for name, info in manifest['members'].items():
        if name in banned or not re.fullmatch(source+r'/db_[0-9]+\.aselmdb', name):
            raise ValueError(f'invalid TRAIN member: {name}')
        path = folder/name
        if path.stat().st_size != info['bytes']:
            raise ValueError(f'wrong member length: {name}')
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != info['sha256']:
                raise ValueError(f'changed member: {name}')


def acquire(source, dest, cap):
    length, etag = SOURCES[source]
    url = BASE+source+'.tar.gz'
    manifest = dict(url=url, etag=etag, length=length, compressed_prefix=cap)
    target = dest/source
    if target.exists():
        old = json.loads((target/'members.json').read_text())
        if any(old[k] != v for k, v in manifest.items()):
            raise ValueError('incompatible source or byte budget')
        verify(dest, source, old)
        return old
    request = Request(url, headers={'Range': f'bytes=0-{cap-1}', 'If-Match': f'"{etag}"'})
    quarantine = reserved(source)
    encountered = set()
    members = {}
    with TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)/source
        staging.mkdir()
        with urlopen(request, timeout=120) as stream:
            if (stream.status != 206 or stream.headers['Content-Range'] != f'bytes 0-{cap-1}/{length}'
                    or stream.headers['ETag'] != f'"{etag}"' or int(stream.headers['Content-Length']) != cap):
                raise ValueError(f'unexpected release or unbounded download: {url}')
            with tarfile.open(fileobj=stream, mode='r|gz', bufsize=1 << 20) as archive:
                partial = None
                try:
                    for entry in archive:
                        if not entry.isfile() or not re.fullmatch(source+r'/db_[0-9]+\.aselmdb', entry.name):
                            continue
                        if entry.name in quarantine:
                            encountered.add(entry.name)
                            continue
                        if entry.size <= 1 << 20:
                            continue
                        partial = Path(tmp)/entry.name
                        h = hashlib.sha256()
                        with partial.open('xb') as f, archive.extractfile(entry) as src:
                            while block := src.read(1 << 20):
                                h.update(block)
                                f.write(block)
                            if f.tell() != entry.size:
                                raise ValueError('short member')
                        members[entry.name] = dict(bytes=entry.size, sha256=h.hexdigest())
                        partial = None
                except tarfile.ReadError as e:
                    if str(e) != 'unexpected end of data' or stream.length != 0:
                        raise
                    # The range normally ends inside the last LMDB.
                    if partial is not None:
                        partial.unlink()
            if stream.length != 0 or quarantine != encountered or not members:
                raise ValueError(f'truncated prefix or missing quarantined members: {source} {quarantine-encountered}')
        manifest['members'] = members
        (staging/'members.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
        staging.rename(target)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dest', type=Path)
    cli.add_argument('--prefix-mib', type=int, default=512)
    cli.add_argument('--source', choices=SOURCES)
    args = cli.parse_args()
    if not 256 <= args.prefix_mib <= 4096:
        cli.error('prefix must be 256..4096 MiB per family')
    args.dest.mkdir(exist_ok=True)
    for source in [args.source] if args.source else SOURCES:
        result = acquire(source, args.dest, args.prefix_mib << 20)
        print(source, len(result['members']), hashlib.sha256((args.dest/source/'members.json').read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
