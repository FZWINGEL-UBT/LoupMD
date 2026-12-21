#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only V49 runtime admission; no accelerator probing or reservation here."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import facto_loader as qa


# Reuse the exact V48 shared-library pins, not its executable whitelist.
QA_LOADER = '22a842eb910a30fc2b06a0144e1054164e1e26932c8d16b07c57d2e42cc86241'
KERNEL = Path('/mnt/homes/zwingel/loup-f4-kernel')
# Do not route the superseded build or its failed-checker predecessor to a device.
INVALID_TREES = {'v49-95acd5efa01a', 'v49-3542e411fa9e'}
INVALID_SOURCES = {'77b4006701dec74982bda265fbfab55833f3790d1ac4f95c4bb60daa4b54eaeb',
                   '22ab3b39b55dce2e266525f808ce28ce3e21159f2c0d47f31ea7ddbe0f7077a3'}


def bundle(sums, pkg):
    """The digest is supplied independently by the build owner, never learned at dispatch."""
    qa._check(Path(qa.__file__), QA_LOADER)
    pkg = Path(pkg).resolve(strict=True)
    if pkg.name in INVALID_TREES or pkg.parent != KERNEL or not re.fullmatch('v49-[0-9a-f]{12}', pkg.name):
        raise ValueError(f'not a V49 tree release: {pkg}')
    manifest = pkg/'sha256sums'
    qa._check(manifest, sums)
    files = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = Path(name)
        if (not re.fullmatch('[a-f0-9]{64}', digest) or path.is_absolute() or '..' in path.parts
                or str(path) != name or name in files):
            raise ValueError(f'invalid or duplicate checksum key: {name}')
        files[name] = digest
    if files['source.tar'] in INVALID_SOURCES:
        raise ValueError('Withdrawn V49 spline convention')
    return pkg, files


def binaries(sm, files):
    sm = str(sm)
    if sm not in ('86', '89'):
        raise ValueError('expected 86 or 89')
    base = f'src{sm}/tools/loup_f_gate1/bin'
    return {path: files[path] for path in (f'{base}/loup_f_train', f'{base}/loup_f_forces',
                                           f'src{sm}/build/loup_f_md/sm_{sm}/loup_f_md')}


def verify(sums, sm, pkg):
    """Verify actual dynamic resolutions for the entire dispatch, not once per frame."""
    pkg, files = bundle(sums, pkg)
    if (os.getenv('PATH', '').split(':', 1)[0] != str(qa.TC/'bin') or
            os.getenv('LD_LIBRARY_PATH') != str(qa.LIB) or os.getenv('LD_PRELOAD') or os.getenv('LD_AUDIT')):
        raise ValueError('require the QA PATH prefix and exclusive LD_LIBRARY_PATH without loader overrides')
    resolved = {}
    for key, digest in binaries(sm, files).items():
        path = pkg/key
        if path.resolve(strict=True) != path:
            raise ValueError(f'aliased executable: {key}')
        qa._check(path, digest)
        text = subprocess.check_output(['/usr/bin/ldd', path], text=True, env=dict(os.environ, LC_ALL='C'))
        deps = {t[0]: t[2] for line in text.splitlines() if len(t := line.split()) >= 3 and t[1] == '=>'}
        if 'not found' in text or any(deps.get(k) != str(qa.LIB/k) for k in qa.LIBRARIES):
            raise ValueError(f'wrong native library resolution for {key}\n{text}')
        resolved[path.name] = digest
    for name, digest in qa.LIBRARIES.items():
        qa._check(qa.LIB/name, digest)
    return dict(host=os.uname().nodename.split('.')[0], sm=str(sm), source=str(pkg/f'src{sm}'),
                sums=sums, binaries=resolved, library_path=str(qa.LIB), libraries=qa.LIBRARIES)


if __name__ == '__main__':
    if len(sys.argv) != 4 and not (len(sys.argv) >= 6 and sys.argv[4] == '--'):
        sys.exit('f4_loader.py SUMS_SHA256 SM PACKAGE_ROOT [-- EXEC ARG ...]')
    print(json.dumps(verify(*sys.argv[1:4]), sort_keys=True), file=sys.stderr, flush=True)
    if len(sys.argv) > 4:
        # Do not insert a child between gpu_guard.py and the approved command.
        os.execvp(sys.argv[5], sys.argv[5:])
