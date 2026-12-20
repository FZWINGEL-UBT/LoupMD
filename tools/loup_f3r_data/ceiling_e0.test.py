#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU edge checks for the additive reference diagnostic, without trained models."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ceiling_e0 import CELLS, counterfactual, least_squares, read_errors, scores, shifts


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('unsafe energy diagnostic input accepted')


def main():
    # Total error scales with the cell; element shifts must not. All six
    # columns have distinct biases to catch recipe or seed transposition.
    count = np.array([[1,0],[0,2],[2,2],[3,1],[2,6]])
    x = count / count.sum(axis=1,keepdims=True)
    bias = np.array([[.002],[-.004]]) * np.arange(1,len(CELLS)+1)
    y = x@bias
    fits = shifts(x,y)
    for additive in fits:
        np.testing.assert_allclose(additive,-bias,atol=1e-14)
    # A previously unseen composition: resid = +0.001 eV/atom = +1 meV/atom
    # for the first model. Its signed 3+1 site shift is exactly -0.5 meV/atom.
    monitor = np.array([[9,3]])
    errors = counterfactual(monitor,monitor/12,np.full((1,len(CELLS)),.001),fits)
    np.testing.assert_allclose(errors[0,0],1.)
    np.testing.assert_allclose(errors[0,1,0],[.5,0,-.5],atol=1e-12)
    np.testing.assert_allclose(errors[0,2,1],[-1,-1.5,-2],atol=1e-12)
    metrics = scores(errors,[0])
    np.testing.assert_allclose(metrics['by_seed'][1][0][2],[.5,.5],atol=1e-12)
    # Pool errors across models, never the predictions (opposite signs).
    expected = np.array([1/3,np.sqrt(1/6)])
    np.testing.assert_allclose(metrics['pooled'][1][0],expected,atol=1e-12)
    for endpoint in metrics['delta_interval95']:
        np.testing.assert_allclose(endpoint[0][0],expected-1,atol=1e-12)
    reject(least_squares,np.tile([.5,.5],(4,1)),np.ones((4,1)))
    reject(least_squares,np.array([[1.,0.],[1.,0.]]),np.ones((2,1)))
    # IRLS resists a gross outlier instead of repeating the LS answer.
    ls,robust = shifts(np.ones((5,1)),np.array([[.001]]*4+[[1.]]))
    assert abs(ls.item()+.2008)<1e-12 and abs(robust.item()+.001)<1e-8
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        path = Path(tmp)/'energy.csv'
        header = 'frame,atoms,residual_eV_atom\n'
        path.write_text(header+'0,4,.003\n1,8,-.004\n')
        y,drift = read_errors(path,[4,8],3.54)
        np.testing.assert_array_equal(y,[.003,-.004])
        np.testing.assert_allclose(drift,np.sqrt(12.5)-3.54)
        reject(read_errors,path,[4,8],3.55)
        reject(read_errors,path,[8,4],3.54)
        for last in ['1,8,nan','0,8,-.004','1,8,inf']:
            path.write_text(header+f'0,4,.003\n{last}\n')
            reject(read_errors,path,[4,8],3.54)
    print('Reference shift sign, units, rank, pooling, IRLS and signed frame alignment passed')


if __name__=='__main__':
    main()
