# SPDX-License-Identifier: GPL-2.0-only
"""Closed-form checks for the rotation-specific parent contrasts and exposure bands."""
from pathlib import Path
import runpy

import numpy as np

score = runpy.run_path(str(Path(__file__).with_name('rotate_gap.score.py')))
paired, bands = score['paired'], score['bands']
# Two parents have different site counts. Within each, the two added rows share the
# same parent weight; doubled support must not double their component RMSE.
counts = np.array([[1,2],[3,6]])
residual = np.array([[4.,4.],[0.,0.]])
sse = np.broadcast_to(3*counts*(residual/1000)**2,(4,3,2,2)).copy()
sse[3] = 4*sse[3]
values = paired(('RF','RT','BF','BT'),sse,counts,2)['estimates']
np.testing.assert_allclose(values['RF']['point'],[2,2])
np.testing.assert_allclose(values['RT-RF']['interval'],np.zeros((2,2)))
np.testing.assert_allclose(values['interaction']['point'],[2,2])
np.testing.assert_allclose(values['interaction']['interval'],[[0,0],[4,4]])
values = paired(('BF24','BT24','BF72','BT72'),sse,counts,2)['estimates']
np.testing.assert_allclose(values['BT72-BF24']['point'],[2,2])

# Count exposure per seed and frame before pooling; distinguish a withheld row
# from a genuinely eligible zero-visit row, even when both have a prediction.
dose = np.array([[0,1],[2,3],[4,5]])
x = bands(sse[0,:,:,0],counts[:,0],dose,True)
assert x['0']['rmse']==4 and x['1']['rmse']==0 and x['4+']['site_fits']==4
assert x['2-3']['frame_fits']==2 and x['2-3']['rmse']==2
x = bands(sse[0,:,:,0],counts[:,0],np.zeros_like(dose),False)
assert set(x)=={'ineligible'} and x['ineligible']['frame_fits']==6
