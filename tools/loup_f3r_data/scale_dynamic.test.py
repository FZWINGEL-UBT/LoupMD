#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
from scale_dynamic_audit import b,membership,require,provenance,keys


def main():
    p=b.Prospective.__new__(b.Prospective)
    p.hard={k:set() for k in ('parents','forms','stems','uids','trajectories','unknown_shapes','g_shapes',
                              'benchmark_ids','g_dynamic','mic')}
    p.g_forms={'Cl1Na1'}
    p.g_parents={'agm001'}
    p.blocked_tags=set()
    p.blocked_stems=set()
    tag='AB_9_spg3'
    stem='AB_oP8_3_a_b'
    p.allow={'agm001':('Cl1Na1',8,stem,tag)}
    ticket=dict(shard='thermal',stem=stem,tag=tag,relation='novel',raw_mic_sha256='aa'*32,serialized_mic_sha256='bb'*32)
    traj='agm003_'+tag+'_1_rattled-relax_x'
    candidate=dict(parent='agm003',uid=traj+'_07',trajectory=traj,step='7',family=stem+':O-Zn',sites='8',
                   reduced_formula='O1Zn1',shard='TRAIN',edition='241018',source='rattled-relax',key='19')
    auth={'thermal':('TRAIN','241018','rattled-relax')}
    def deny(change=None,claim=None,locked=(),overlay=()):
        try:
            membership(candidate|(change or {}),ticket|(claim or {}),auth,set(locked),p,set(overlay))
        except ValueError:
            return
        raise AssertionError('unsafe dynamic admission')
    require(membership(candidate,ticket,auth,set(),p,set())[0]=='thermal','valid trajectory')
    deny(locked=[('thermal','19')])
    deny(overlay=['O1Zn1'])
    deny(claim={'relation':'repeat'})
    for key,value in (('step','8'),('key','019'),('trajectory',traj+'_07'),('reduced_formula','Cl1Na1'),
                      ('source','aimd-from-PBE-1000-nvt'),('edition','251210')):
        deny({key:value})
    for key,value in (('trajectories',traj),('g_dynamic','agm003'),('benchmark_ids','agm003'),('mic','bb'*32)):
        p.hard[key].add(value)
        deny()
        p.hard[key].clear()
    # Exercise the actual pre-label nomination closure without opening XYZ.
    tickets,approved,locked=provenance(keys.manifest())
    print(len(tickets),'QA-ticket witnesses;',len(approved),'members;',len(locked),'locked keys; dynamic edge gates passed')


if __name__=='__main__':
    main()
