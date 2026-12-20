#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Terminal-only native FACTO-S reconstruction on the paired mixed T24 panel."""

import argparse
import tempfile
from pathlib import Path

import medium_development as medium
from medium_development import SEEDS, dev, million, prior, require

CONTROLS = '621ac19065106c0d55ab8fc4643f0629cbfa0c43e756f21e04b0007df02569f8'
MEDIUM = '58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f'
SCORES = '65b140583aa1ea72d750cd48acaafb919cbf4bb590cbfa3d7b258ad55dae8c2b'


class Facto:
    angular = True  # Load the signed arch-specific native binaries, not the legacy B0 tools.
    legacy = False
    epochs = 24
    points = (24,)
    runs = tuple(f'FT-{s}' for s in SEEDS)
    site_arms = ()
    arm,option = 'FT','--facto-s'

    def __init__(self,build,runner):
        require(runner.COUNT==4255308 and runner.MEDIUM==MEDIUM,'Wrong FT version or comparison')
        self.engine,self.source = build['pin'],build['archive']
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.count,self.metrics = {'FT':runner.COUNT},runner.metrics


def controls(root,out):
    million.require_hash(root/'controls.json',CONTROLS)
    saved = dev.load(root/'controls.json')
    archive = root.parent/'loup-f3r-medium-e24'
    folder = out.parent/'medium-e24'
    path = folder/'medium_development_e24.json'
    million.require_hash(path,SCORES)
    reference = dev.load(path)
    old = prior.controls(archive,folder)
    study = medium.audit(archive,folder,old,MEDIUM)
    require(saved['medium']==MEDIUM and saved['draw']==reference['training']['draw'] and
            study[2]==reference['training'] and set(saved['commands'])==set(Facto.runs),
            'Different M admission or T order')
    for key in Facto.runs:
        require(saved['commands'][key][-2:]==[Facto.option,'1'],'Not the signed reconstruction')
    return archive,folder,old,study,reference


def clocks(fits):
    result = {}
    for key,(folder,receipt,record) in fits.items():
        plan = dev.load(folder/'plan.json')
        result[key] = dict(host=plan['host'],gpu=plan['gpu'],train_s=record['curve'][-1]['train_s'],
                           wall_s=receipt['wall_s'],peak_kib=receipt['memory']['peak_kib'])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('controls','audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--prepared',help='Approved FT prepared.json SHA256')
    cli.add_argument('--training',help='Approved FT results/facto_e24.json SHA256')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    archive,folder,old,study,ref = controls(root,out)
    costs = clocks({**old[1],**study[1]})
    if args.stage=='controls':
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp)/'replay.json'
            dev.save(path,medium.score(archive,folder,old,study))
            million.require_hash(path,SCORES)
        print('Reproduced',SCORES,'with costs for',len(costs),'control fits')
        return
    require(args.prepared and args.training,'Both signed FT admissions required')
    import facto_t24 as runner
    prep,build,_ = runner.approved(root,args.prepared)
    require(prep['commands']==dev.load(root/'controls.json')['commands'],'FT invocation changed')
    release = medium.admit(root,old,args.training,root/'results/facto_e24.json',args.prepared,
                           runner,Facto(build,runner),prep,build)
    mode,fits,signed = release
    signed.update(controls=CONTROLS,medium_scores=SCORES)
    path = out/'audit.json'
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path))
        return
    require(dev.load(path)==signed,'Changed FT admission')
    if args.stage=='predict':
        for name in mode.runs:
            dev.predict(root,out,name,False,mode)
        return
    result = medium.score(archive,folder,old,study,facto=(out,release,ref))
    result['clocks'] = {**costs,**clocks(fits)}
    path = out/'facto_development_e24.json'
    if args.stage=='score':
        require(not path.exists(),'Use a new receipt')
        dev.save(path,result)
    else:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            replay = Path(tmp)/'verify.json'
            dev.save(replay,result)
            million.require_hash(replay,dev.sha256(path))
    print(dev.sha256(path))


if __name__=='__main__':
    main()
