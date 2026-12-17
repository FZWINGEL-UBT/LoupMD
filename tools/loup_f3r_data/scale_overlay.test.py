#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
from scale_overlay import read_supplement,identities,require


def main():
    a=['first','Cl1Na1']
    b=['second','C1']
    def read(rows):
        return read_supplement(iter([['parent','reduced_formula'],*rows]),{'first','second'})
    require(read([a,b])=={'first':'Cl1Na1','second':'C1'},'canonical mapping')
    for corrupt in ([a],[a,b,b],[a,['other','C1']],*([a,['second',form]] for form in
                    ('Na1Cl1','NaCl','Xx1','C1C1','C0','C2O2','C1.0','C01','C1_',''))):
        try:
            read(corrupt)
        except ValueError:
            continue
        raise AssertionError('unsafe supplemental formula or ID set')
    ids,prior=identities()
    require(len(ids-prior.keys())==24621,'unexpected benchmark residual')
    print('Public mapping closure, multiplicity, reduction, vocabulary and formatting gates passed')


if __name__=='__main__':
    main()
