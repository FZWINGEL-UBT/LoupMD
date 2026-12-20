"""Verify the V48 (7e80c7090b4e) runtime per study slot, then optionally exec its guarded group."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


TC = Path('/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain')
LIB = TC/'lib'
LIBRARIES = {
    'libcublas.so.13': '4b884c8d6fd3a30af775172299e5962ead434a71df9e7c608bf02c6fffca1573',
    'libcublasLt.so.13': '27920274e3f9d3f16df5a35ff611b1ef2eefa6019a2fecc67f3456f4dc9e866d',
    'libstdc++.so.6': '10f0d3c46c070acd4abea2ccf2500ff0ec77e9b90154b82ea2720dba05510cb9',
    'libgcc_s.so.1': '5444fbe71e8cfe3bd05cdf2b44bd8c2e553e6e7e276977089b5e4e1a1ceed531',
}
# Train, forces, MD in the signed native package (sha256sums 386962a83790...).
BINARIES = {
    '86': ('391e0c4e92fdbaf66fb6774aa3c72593091f2d5b464ec75803ccc0f201c3f138',
           '159a8f767d553dcde264404b2f9fe7c5171342d1a4fc12cfd446217c1e1a6b05',
           '183543eb967a3d0448584c4685d67263ed80570da8c982a5461756f082155310'),
    '89': ('c87268eb561dcfa24afacc234afa9b93ddec8b3740c947f4b20fa349c88f7318',
           'c61e9310d01ef4c5c32d6c16e46afd635de5972f5d2eb318aa8dd63acd980e3e',
           '02ce443c1b5f17b8f62b086bf1b25ceacced79cd7499640e6b526c92141274d1'),
}


def _check(path, digest):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f'not the QA release: {path}')


def verify(sm, src):
    """CPU only. Verify each library once and the resolution of every signed consumer."""
    sm, src = str(sm), Path(src).resolve(strict=True)
    if (os.getenv('PATH', '').split(':', 1)[0] != str(TC/'bin') or
            os.getenv('LD_LIBRARY_PATH') != str(LIB) or os.getenv('LD_PRELOAD') or os.getenv('LD_AUDIT')):
        raise ValueError('expected exact FACTO QA PATH prefix and LD_LIBRARY_PATH, no loader overrides')
    folder = src/'tools/loup_f_gate1/bin'
    paths = (folder/'loup_f_train', folder/'loup_f_forces', src/f'build/loup_f_md/sm_{sm}/loup_f_md')
    resolved = {}
    for binary, digest in zip(paths, BINARIES[sm], strict=True):
        _check(binary, digest)
        text = subprocess.check_output(['/usr/bin/ldd', binary], text=True, env=dict(os.environ, LC_ALL='C'))
        deps = {t[0]: t[2] for line in text.splitlines() if len(t := line.split()) >= 3 and t[1] == '=>'}
        if 'not found' in text or any(deps.get(k) != str(LIB/k) for k in LIBRARIES):
            raise ValueError(f'different QA loader resolution: {binary}\n{text}')
        resolved[binary.name] = digest
    for name, digest in LIBRARIES.items():
        _check(LIB/name, digest)
    return dict(host=os.uname().nodename, sm=sm, source=str(src), binaries=resolved,
                library_path=str(LIB), libraries=LIBRARIES)


if __name__ == '__main__':
    if len(sys.argv) != 3 and not (len(sys.argv) >= 5 and sys.argv[3] == '--'):
        sys.exit('facto_loader.py SM SRC [-- EXEC ARG ...]')
    print(json.dumps(verify(*sys.argv[1:3]), sort_keys=True), file=sys.stderr, flush=True)
    if len(sys.argv) > 3:
        # Preserve gpu_guard.py as the direct parent; do not insert an extra child.
        os.execvp(sys.argv[4], sys.argv[4:])
