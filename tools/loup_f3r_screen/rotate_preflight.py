# SPDX-License-Identifier: GPL-2.0-only
"""Bind independent E24 and H72 releases to the same approved TRAIN-only proof."""

from pathlib import Path
import re
import tarfile

import rotate_proof as cpu
from rotate_proof import g, sp, require, save, sha256

STATIONS = {'trillian': (42, ('RF','BT','BF','RT')), 'leto': (43, ('BT','RF','RT','BF')),
            'leeloo': (44, ('RT','BF','BT','RF'))}
MODES = {'F':'base','T':'rotate'}
RUNNER = Path(__file__).with_name('rotate.py')
GATE = g.angular.GATE


def order(host,backbone):
    seed,arms = STATIONS[host]
    if backbone=='both':
        return arms
    require(backbone in ('R','B'),'Unknown investment control')
    return tuple(backbone+t for t in ('TF' if seed==43 else 'FT'))


def release(root,audit_pin):
    cache = root.parent
    old,primary,manifest = cpu.controls(root)
    audit = g.checked(cache/'loup-f3r-rotate-audit-v1/audit.json',audit_pin)
    folder = cache/cpu.ROOT
    proof = g.checked(folder/'proof.json',audit['preflight_sha256'])
    require(primary['release']==proof['release']==audit['manifest_sha256'] and
            primary['boundary']==proof['boundary']==audit['primary_audit_sha256'] and
            proof['curation']==audit['curation_sha256']==sp.CURATION and proof['control']==sp.CONTROL and
            proof['primary']==cpu.PRIMARY and proof['epochs']==audit['epochs']==72 and proof['period']==24 and
            proof['triplets']==audit['triplets']==1073202 and proof['parents']==audit['parents']==1474556 and
            proof['orders']==audit['orders'] and proof['eligible']=={'F':1474560,'T':4137311},'Independent gate mismatch')
    require(sha256(cpu.DRAW)==proof['source'] and sha256(Path(cpu.__file__))==proof['script'],'Changed replay source')
    for key,name in cpu.OUTPUTS.items():
        require((root/name).samefile(folder/name) and sha256(root/name)==proof[key],f'Wrong {key}')
    return old,manifest,proof,audit['preflight_sha256']


def build(root,pin,proof):
    # NativeEngine supplies one production archive for both architectures.
    package = root.parent/'loup-f3r-kernel/backbone44'
    archive = package/'source.tar'
    require(re.fullmatch('[a-f0-9]{40}',pin),'Use full native SHA')
    with tarfile.open(archive,'r:') as t:
        require(t.pax_headers.get('comment')==pin,'Wrong git archive')
    sums = package/'sha256sums'
    signed = {k:v for v,k in (r.split() for r in sums.read_text().splitlines())}
    builds = {}
    for sm in (86,89):
        src = root/f'src{sm}'
        require(src.samefile(package/src.name),'Not the shared native package')
        for name,expected in proof['headers'].items():
            require(sha256(src/GATE/name)==expected,'Wrong native parent sampler or parser')
        files = {}
        for path in [*(GATE/'bin'/name for name in g.angular.TARGETS),Path(f'build/loup_f_md/sm_{sm}/loup_f_md')]:
            digest = sha256(src/path)
            require(signed[(Path(src.name)/path).as_posix()]==digest,f'Changed {path}')
            files[path.name]=digest
        md = files.pop('loup_f_md')
        builds[str(sm)]=dict(binaries=files,md=md)
    return dict(pin=pin,archive=sha256(archive),package=str(package),sha256sums=sha256(sums),builds=builds)


def commands(root,old,backbone,epochs):
    # Start with exactly the historic V42 --load-ckpt optimizer policy and
    # physical 5M order. Never pass an architecture option on the V42 path.
    result = {}
    for host,(seed,_) in STATIONS.items():
        base = sp.recipe(root.parent/cpu.ARCHIVE,old,'M5',seed)
        sm = old['fits'][f'G-{seed}']['plan']['sm']
        base[0]=str(root/f'src{sm}'/GATE/'bin/loup_f_train')
        base[base.index('--epochs')+1]=str(epochs)
        for arm in order(host,backbone):
            args = [*base,'--parent-draw',MODES[arm[1]],'--parent-anchor','1474560','--parent-period','24']
            if arm[0]=='B':
                args.extend(['--ace-backbone','1'])
            result[f'{arm}-{seed}']=args
    return result


def configuration(root,audit_pin,md,backbone,prior):
    epochs = 24 if backbone=='both' else 72
    require(root.name==f'loup-f3r-rotate-e{epochs}' and (epochs==72)==bool(prior),
            'E24 needs both backbones; H72 needs one and the approved E24 receipt')
    old,manifest,proof,proof_sha = release(root,audit_pin)
    info = build(root,md,proof)
    if prior:
        earlier = root.parent/'loup-f3r-rotate-e24/results/rotate_e24.json'
        signed = g.checked(earlier,prior)
        require(signed['build']==info and signed['proof']==proof_sha and signed['boundary']==audit_pin and
                signed['epochs']==24 and signed['table_sha256']==sha256(earlier.with_suffix('.csv')),
                'H72 changed E24 build or approved draws')
    recipes = commands(root,old,backbone,epochs)
    first = next(iter(recipes.values()))
    frozen = dict(inputs=first[1:first.index('--load-ckpt')],epochs=epochs,backbone=backbone,
                  orders={h:list(order(h,backbone)) for h in STATIONS})
    meta = dict(epochs=epochs,backbone=backbone,prior=prior,control=sp.CONTROL,curation=sp.CURATION,
                release=proof['release'],boundary=audit_pin,primary_audit=proof['boundary'],proof=proof_sha,
                commands=recipes,capacity=proof['capacity'],runner=sha256(RUNNER),preflight=sha256(Path(__file__)),
                **{k:proof[k] for k in cpu.OUTPUTS})
    return old,manifest,info,frozen,meta


def prepare(root,audit_pin,md,backbone,prior):
    _,manifest,info,frozen,meta = configuration(root,audit_pin,md,backbone,prior)
    sp.verify_data(root,manifest)
    save(root/'build.json',info)
    save(root/'frozen.json',frozen)
    save(root/'prepared.json',dict(meta,build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json')))
    print('PREPARED',sha256(root/'prepared.json'))


def approved(root,pin):
    p = g.checked(root/'prepared.json',pin)
    build_info = g.checked(root/'build.json',p['build'])
    frozen = g.checked(root/'frozen.json',p['frozen'])
    old,manifest,info,expected,meta = configuration(root,p['boundary'],build_info['pin'],p['backbone'],p['prior'])
    require(build_info==info and frozen==expected and p==dict(meta,build=p['build'],frozen=p['frozen']),
            'Changed signed campaign')
    return old,manifest,info,p
