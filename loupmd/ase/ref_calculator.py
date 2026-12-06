"""float64 CPU calculator on a .loup bundle, for scoring fine-tuned bundles where a MACE ``.model`` is expected.

A fine-tuned ``.loup`` has no exact MACE ``.model`` counterpart: the trainer changes the folded tensors directly (for
example layer 0's per-species ``first_C0`` blocks, a fold of the embedding, ``linear_up``, the radial output layer
and ``linear_1``), so they need not factor back into MACE's parameters. This calculator evaluates the bundle itself
with the float64 reference executor of ``loupmd.export.ref_generic`` (autograd forces and stress, ASE's neighbour
list), the same algorithm as the GPU engine. The radial tables are the bundle's float32 spline coefficients,
evaluated in float64.

``base_model`` is the MACE checkpoint the bundle was exported from (before fine-tuning); only its symmetric
contraction programs are read, never its weights.

    from loupmd.ase.ref_calculator import LoupRefCalculator
    atoms.calc = LoupRefCalculator("finetuned.loup", "mace-mh-1.model")
"""
from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress


class LoupRefCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, bundle, base_model, **kwargs):
        super().__init__(**kwargs)
        from loupmd.export.ref_generic import Reference

        self.ref = Reference(str(bundle), str(base_model))

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f, s = self.ref.evaluate(self.atoms)
        self.results = {"energy": e, "free_energy": e, "forces": np.asarray(f, dtype=np.float64)}
        if self.atoms.cell.rank == 3 and all(self.atoms.pbc):
            self.results["stress"] = full_3x3_to_voigt_6_stress(np.asarray(s, dtype=np.float64))
