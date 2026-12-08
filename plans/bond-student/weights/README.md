# Running the water checkpoints

The standard native evaluator can load the [four-function student](water_radial4_dense.loupt) or its [pressure-calibrated version](water_radial4_calibrated_dense.loupt). Both express the four learned functions in the ordinary eight-function radial basis and preserve the fitted energy in real arithmetic. The remaining conventional, shortened-radius and Wave 15 checkpoints also carry their own full model definitions.

To reproduce the **four-function whole-MD timing**, use the [private radial-engine build](../diagnostics/radial-engine/README.md) with the [compact model](water_radial4_table.loupt) or [calibrated compact model](water_radial4_calibrated_table.loupt). Set `LOUPT_WS_RANK4` to the absolute path of the [matching four-by-eight basis](water_radial4_basis.txt) and use DG2. Both compact files require that basis. Loading a compact file alone in the conventional native evaluator gives unrelated energies and forces.

The separate bond-centered prototype runs through [predict_water.py](../diagnostics/water/predict_water.py). It reads the bond and site weights in its own directory. The [measurement record](../measurements.json) gives hashes and the [benchmark report](../frontier.md) identifies the intended workload for each checkpoint.
