# Does longer exposure change the MIRAP-S fit deficit?

Use the [same 2,046 fixed OMat24 development–TRAIN pairs](MT_GAP.md), 27,721 sites on each side and three paired seeds. Reuse MT24 raw predictions and [BT24 and BT72 frame errors](ROTATE_GAP.md) under their signed hashes. Score only the three new MT72 terminal EMA checkpoints. Match independent signed long120 predictions on every shared development site before comparison. No rotating-sibling supplement, clock selection, extra fitting or new labels.

Report H72 minus E24 for each architecture, and **(MT72−MT24)−(BT72−BT24)** for DEV, TRAIN and DEV−TRAIN. A negative change in a side's RMSE contrast means the MIRAP-S deficit shrank on that side. Keep all sites, origins, arms and seeds paired in the 10,000 DEV-formula bootstrap draws from the E24 analysis; percentile 95% intervals condition on the three fits. Reproduce earlier terminal values, changes and intervals from the archived records first.

Require every matched TRAIN row to receive exactly three times its earlier presentations in the signed 72-epoch T order. These are separately annealed fits, not 48 more epochs appended to the E24 checkpoint. Comparing two horizons does not establish a plateau, isolate the learning-rate schedule or measure a data floor.
