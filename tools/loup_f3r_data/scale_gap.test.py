# SPDX-License-Identifier: GPL-2.0-only
"""Closed-form checks: component pooling, matching, paired intervals, common subset."""
import numpy as np

from scale_gap import estimates

# Two uneven pairs: arm G TRAIN always has 2 meV/A residual, DEV has
# a 4 meV/A residual only on the smaller pair and only on seed 42.
sites = np.array([1,3])
sse = np.zeros((4,3,2,2))
sse[:,0,0,0] = 3*.004**2
sse[:,:,:,1] = 3*sites*.002**2
sse[2,:,:,1] = 3*sites*.003**2
sse[3,1,1,0] = 9*.006**2
full = estimates(sse,sites,np.array([1,0]))['scores']
common = estimates(sse,sites,np.array([0]))['scores']
np.testing.assert_allclose(full['G']['point'],[4/np.sqrt(12),2,4/np.sqrt(12)-2])
np.testing.assert_allclose(full['G']['by_seed'],[[2,2,0],[0,2,-2],[0,2,-2]])
np.testing.assert_allclose(full['M5-G']['interval'],[[0,1,-1],[0,1,-1]],atol=1e-12)
np.testing.assert_allclose(full['M3-G']['interval'],np.zeros((2,3)))
np.testing.assert_allclose(common['G']['point'][0],4/np.sqrt(3))
np.testing.assert_allclose(common['X3-M3']['interval'],np.zeros((2,3)))
np.testing.assert_allclose(full['X3-M3']['point'][2],np.sqrt(124/12)-4/np.sqrt(12))
