#!/usr/bin/env python3
"""Make an isolated control build for the 17 Dec Relay experiment.

Use the LoupGYM-matrix-moment/src/train/relay sources pinned below. No
checkout modifications. Run build.sh in the emitted directory with
LOUPT_INCLUDE pointing at LoupMD-fasttiers/src/train/loupt. Fit modes
2 and 3, otherwise identical. Do not compare speed in this padded build.
The original executable must be able to check both RLY1 outputs.
"""

import argparse
import hashlib
from pathlib import Path

PINS = {
    'dynamics.cuh': 'b2483f01c3d345a58b96cb9b1ecce80861de0756c7b0c950fe53eb30b9d121c1',
    'kernels.cuh': '041ea7fece7cac1698eea49397edea4077f91a3be6192af5008771bc4819b7e8',
    'relay.cuh': '9d9675c24934f7bf90a93cb1873c75e2bbf369737d8ff9b3f7e75211660f2b37',
    'soap.cuh': 'dda8482ab2d30a28e8b24c410ad2a2c9afe56f68d418f47bd02ea1816823d0b0',
    'train.cuh': '04c28f887960da8bb7764dda55ac853d24a9f0761e16fd2a1e3f39b4ceb27666',
    'main.cu': '03a6ce878e65e46d25d92dc26950c870b3e165896ebf0705a7e4bf32d7d00418',
    'build.sh': 'ab562e2f42a6f05ce549490ae762c5c44553f9b1c3fdc18aca5fdaebdbbc0ddf',
    '../lrsk/lrsk_full_soap.cuh': '8f8713a11b4678012f7470f4be0024d04081c2a936e6b1d9e4919f1397726a07',
}

# Keep the mode-3 optimizer and layout in both arms. The padded control
# omits theta at the injection site and its transpose, not the polar pass.
# Emit the control in the original compact mode-2 layout (drop padding).
START = '''    if (m.c.ns!=3 || (m.c.mode!=2 && m.c.mode!=3))
        throw std::invalid_argument("paired STO modes 2 and 3 only");
    const bool polar=m.c.mode==2;
    m.c.mode=3;
    m.p.resize(m.c.size());
    m.init(f,seed);
    for (int z=0;z<m.c.ns;++z)
        std::fill_n(m.p.data()+z*m.c.stride()+m.c.prepass(),15*m.c.ns,0.f);
    auto train=pack(f,m.c,m.offset),dev=pack(valid,m.c,m.offset);
'''
CALIBRATE = '''    // 5 is internal only. Same allocations as 3, but neither the
    // scalar-only (3) nor the all-moment (4) multiplier is used.
    if(polar)net.tangent.c.mode=net.predict.c.mode=5;
    net.calibrate(m,train,f);
    m.save(path+".start");
    net.score(dev,net.p.p).print("initial");'''
SAVE = '''                if(polar){
                    auto cfg=m.c;cfg.mode=2;
                    Model compact(cfg);compact.offset=m.offset;compact.norm=m.norm;
                    for(int z=0;z<cfg.ns;++z){
                        const float* p=m.p.data()+z*m.c.stride();
                        float* q=compact.p.data()+z*cfg.stride();
                        std::copy_n(p,cfg.prepass(),q);
                        std::copy_n(p+m.c.source(),cfg.stride()-cfg.source(),q+cfg.source());
                    }
                    compact.save(path);
                }else m.save(path);'''


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('dest', type=Path)
    args = cli.parse_args()
    if args.dest.exists():
        cli.error('choose a fresh experiment root')
    for name, pin in PINS.items():
        text = (args.source/name).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != pin:
            raise ValueError(f'not the archived Relay source: {name}')
        if name == 'train.cuh':
            text = text.replace('    m.init(f,seed);auto train=pack(f,m.c,m.offset),dev=pack(valid,m.c,m.offset);\n', START)
            text = text.replace('net.calibrate(m,train,f);', '\n'+CALIBRATE)
            text = text.replace('                m.save(path);', SAVE)
            if not all(s in text for s in (START, CALIBRATE, SAVE)):
                raise ValueError('control injection incomplete')
        target = args.dest/'relay'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', newline='\n') as f:
            f.write(text)


if __name__ == '__main__':
    main()
