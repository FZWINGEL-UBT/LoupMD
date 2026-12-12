"""``lm.load`` and ``ForceField``: a model resolved, trusted and ready to be exported for a structure's elements.

``load`` finds the checkpoint file and applies the trust rule; it reads nothing else and needs no torch. The bundle
for a structure is exported at the first evaluation (or simulation), for the structure's elements; a structure with
an element the model has no embedding for is refused before that. The engine is kept while the elements fit the
loaded bundle.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from . import models
from .errors import BackendError, InputError, ModelElementError, PlanRefused


def probe_checkpoint(path):
    """What a checkpoint outside the label table holds (``loupmd._probe`` in a process of its own, which needs
    torch and mace-torch): a dict with ``elements``, ``heads`` and ``r_max``, or ``None`` when it cannot be read
    here. The caller has applied the trust rule."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("mace") is None:
        return None
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(__file__).resolve().parents[1]),
                                                    env.get("PYTHONPATH")) if p)
    done = subprocess.run([sys.executable, "-m", "loupmd._probe", str(path)], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        return None
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def _symbols(numbers):
    from ase.data import chemical_symbols

    return [chemical_symbols[z] for z in numbers]


def _element_text(numbers):
    """``H, C, N`` for a short list; ranges for a long one: ``H to Bi (Z 1-83) and Ac to Pu (Z 89-94)``."""
    numbers = sorted(numbers)
    if len(numbers) <= 20:
        return ", ".join(_symbols(numbers))
    runs, start = [], numbers[0]
    for previous, current in zip(numbers, numbers[1:] + [None]):
        if current != previous + 1:
            runs.append((start, previous))
            start = current
    names = [f"{_symbols([a])[0]} to {_symbols([b])[0]} (Z {a}-{b})" if a != b else _symbols([a])[0] for a, b in runs]
    return " and ".join(names) if len(names) <= 2 else ", ".join(names)


class ForceField:
    """A loaded model. Made by ``lm.load``; holds the engine once a structure was evaluated."""

    def __init__(self, resolved, digest, *, head=None, charge=None, spin_multiplicity=None, device=0,
                 engine_factory=None, ensure_bundle=None, probe=None, environ=None):
        entry = resolved.label
        known = entry.checkpoint if entry is not None else models.checkpoint_of_digest(digest)
        self.path, self.sha256 = resolved.path, digest
        self.label = entry.label if entry is not None else None
        self.head = head if head is not None else (entry.head if entry is not None else None)
        self.charge, self.spin_multiplicity, self.device = charge, spin_multiplicity, int(device)
        self.elements = known.elements if known is not None else None     # None: not known before a probe
        self.r_max_A = known.r_max_A if known is not None else None
        self.heads = known.heads if known is not None else None
        if known is not None and len(known.heads) > 1:
            # A released multi-head file given by path follows its label's rule (no default head), so that the head
            # that runs, its training functional (the D3 parameters) and the bundle are one head's.
            if self.head is None:
                raise InputError(f"{resolved.path.name} has several heads and no default",
                                 next_step=f"Pass head= one of {', '.join(known.heads)}.")
            if self.head not in known.heads:
                raise InputError(f"{resolved.path.name} has no head {self.head!r}",
                                 next_step=f"Its heads are {', '.join(known.heads)}.")
        self.licence = known.licence if known is not None else None
        # MACE-POLAR-1: k-space electrostatics (no cell relaxation, no tiled execution).
        self.long_range = known is not None and known.model_type == "PolarMACE"
        # The training functional of the head that runs: from the checkpoint's table, so a known file given by path
        # (no label) or a label with another head= gets it too (it selects the D3 parameters).
        if known is not None:
            key = self.head if self.head is not None else (known.heads[0] if known.heads else "")
            self.functional = known.head_functionals.get(key)
        else:
            self.functional = entry.functional if entry is not None else None
        self.family = known.family if known is not None else None
        self.engine = None                 # the LoupEngine of the last structure
        self.last_bundle = None
        self.last_execution = None         # of the engine made last by new_engine: {"mode", "receivers", "plan"}
        self.bundle = None                # its bundle file
        self._bundle_elements = frozenset()
        self._system = None                # (atomic numbers, skin) the engine's system was set with
        self._ext_field = None             # pending/active (phi_ext, grad_phi_ext, hess_phi_ext) or None
        self._ext_field_dirty = False      # True when _ext_field needs to be pushed to self.engine
        self._probed = known is not None
        self._engine_factory, self._ensure_bundle, self._probe, self._environ = (engine_factory, ensure_bundle, probe,
                                                                                 environ)
        if known is None and models.is_loup_bundle(resolved.path):
            self._learn()

    @property
    def name(self) -> str:
        return self.label or self.path.name

    def __repr__(self):
        head = f", head {self.head}" if self.head else ""
        return f"ForceField({self.name}: {self.path.name}, SHA-256 {self.sha256[:16]}...{head})"

    def _learn(self):
        """For a file outside the table: read metadata once (.loup binary header or checkpoint probe)."""
        if self._probed:
            return
        self._probed = True
        if models.is_loup_bundle(self.path):
            from .export.bundle import read_bundle

            meta, tensors = read_bundle(self.path)
            raw_z = meta.get("Z", "")
            if isinstance(raw_z, str):
                elems = tuple(sorted(int(z) for z in raw_z.split(",") if z.strip()))
            else:
                elems = tuple(sorted(int(z) for z in raw_z))
            self.elements = elems
            self.heads = ()
            r_max_arr = tensors.get("r_max")
            if r_max_arr is not None:
                import numpy as np
                self.r_max_A = float(np.asarray(r_max_arr).reshape(-1)[0])
            self.has_builtin_disp = bool(int(meta.get("has_builtin_disp", 0)))
            disp_disabled = (self._environ or os.environ).get("LOUP_ILMLIP_DISP", "1") == "0"
            arch = str(meta.get("arch", "bundle"))
            self.family = "ilmlip-disp" if (self.has_builtin_disp and not disp_disabled) else arch
            self.long_range = (arch == "polar")
            self.bundle = self.path
            self._bundle_elements = frozenset(elems)
            return
        found = (self._probe or probe_checkpoint)(self.path)
        if not found:
            return
        self.elements = tuple(sorted(int(z) for z in found["elements"]))
        self.heads = tuple(found.get("heads") or ())
        self.r_max_A = found.get("r_max")
        if self.head is None and len(self.heads) > 1:
            raise InputError(f"{self.path.name} has several heads and no default",
                             next_step=f"Pass head= one of {', '.join(self.heads)}.")
        if self.head is not None and self.heads and self.head not in self.heads:
            raise InputError(f"{self.path.name} has no head {self.head!r}",
                             next_step=f"Its heads are {', '.join(self.heads)}.")

    def check_elements(self, atomic_numbers):
        """Raise ``ModelElementError`` if the model has no embedding for one of ``atomic_numbers``. Nothing is
        exported before this passed."""
        self._learn()
        if self.elements is None:
            return                                   # unknown here: the exporter reports it
        missing = sorted({int(z) for z in atomic_numbers} - set(self.elements))
        if missing:
            raise ModelElementError(
                f"the structure has {', '.join(_symbols(missing))}, which {self.name} has no embedding for",
                why=f"its elements are {_element_text(self.elements)}")

    def _check_periodic(self, atoms):
        if not all(atoms.pbc):
            raise PlanRefused(
                f"the structure has pbc={tuple(bool(p) for p in atoms.pbc)}; LoupMD needs a cell periodic in all "
                "three directions",
                next_step="Put a molecule or a slab in a box with vacuum (at least the model's cutoff on each open "
                          "side) and set pbc=True.")

    def new_engine(self, atoms, skin=0.5, capacity=None, extra_elements=()):
        """An engine of its own for ``atoms`` with the system set: what a ``Simulation`` runs on, so that
        evaluating other structures with this force field does not disturb the run.

        ``capacity`` (a ``CapacityConfig``; ``None`` is the whole-system engine without a plan): with ``"auto"`` the
        engine plans the execution first (``loup_plan_execution``) and a system that does not fit the GPU whole gets
        a :class:`~loupmd.tiled_engine.TiledEngine`; ``"tiled"`` always does, and ``"wavefront"`` with the wavefront
        schedule forced (two-layer models, S5-T08). ``last_execution`` then holds ``{"mode", "receivers", "plan"}``
        (mode ``"whole"``, ``"tiled"`` or ``"wavefront"``). ``extra_elements``: atomic numbers the bundle
        carries beyond the structure's (species events and transmute moves, S6-T01 and S6-T03)."""
        from . import _core
        from .config import CapacityConfig

        self._check_periodic(atoms)
        if capacity is not None and not isinstance(capacity, CapacityConfig):
            raise InputError(f"capacity must be a CapacityConfig or None, got {type(capacity).__name__}")
        if capacity is not None:
            reasons = []
            if capacity.state == "host":
                reasons.append("state='host' (the tiled state in pinned host memory) is not in this version (plan "
                               "task S5-T07)")
            if reasons:
                raise PlanRefused(reasons, next_step="Use capacity 'auto', 'whole' or 'tiled' with state 'auto' or "
                                  "'device'.")
        numbers = sorted({int(z) for z in atoms.numbers} | {int(z) for z in extra_elements})
        self.check_elements(numbers)
        factory = self._engine_factory
        if factory is None:
            from . import _core

            factory = _core.LoupEngine
        if self.bundle is not None and set(numbers) <= self._bundle_elements:
            bundle = self.bundle
        else:
            ensure_bundle = self._ensure_bundle
            if ensure_bundle is None:
                from . import bundles

                ensure_bundle = bundles.ensure_bundle
            bundle = ensure_bundle(self.path, numbers, head=self.head, charge=self.charge,
                                   spin_multiplicity=self.spin_multiplicity, environ=self._environ)
        engine = factory(bundle, device_id=self.device)
        self.last_bundle = bundle                  # of the engine made last, for the run's record
        self.last_execution = {"mode": "whole", "receivers": 0, "plan": None}
        mode = capacity.mode if capacity is not None else "whole"
        plan = None
        if mode == "auto" and hasattr(engine, "plan_execution"):
            engine.set_execution(capacity.exec_mode, capacity.receivers or 0, capacity.memory_fraction)
            plan = engine.plan_execution(atoms.numbers, atoms.positions, atoms.cell.array, float(skin))
            mode = "tiled" if plan.mode == _core.LOUP_EXEC_TILED else "whole"
        if mode in ("tiled", "wavefront"):
            from .tiled_engine import TiledEngine

            receivers = capacity.receivers or (plan.receivers if plan is not None else 0)
            tiled = TiledEngine(engine, receivers, capacity.memory_fraction, wavefront=mode == "wavefront")
            tiled.set_system(atoms.numbers, atoms.get_masses(), skin=float(skin))
            # After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Sec. II.A, Algorithm 1 (ERSTREAM_IDEAS.md item 2): a
            # long-range model's wavefront runs the tiled call's order around its whole-system head, which reads every
            # atom's rows of every layer at once
            if mode == "wavefront" and self.long_range:
                mode = "tiled"
            self.last_execution = {"mode": mode, "receivers": receivers, "plan": plan}
            return tiled
        self.last_execution["plan"] = plan
        engine.set_system(atoms.numbers, atoms.get_masses(), skin=float(skin))
        return engine

    def engine_for(self, atoms, skin=0.5):
        """The engine with ``atoms``' system set: exports the bundle and creates the engine when the elements are
        not in the loaded bundle, and sets the system when the atomic numbers or the skin changed."""
        self._check_periodic(atoms)
        numbers = tuple(int(z) for z in atoms.numbers)
        system = (numbers, float(skin))
        if system == self._system:
            return self.engine
        if not set(numbers) <= self._bundle_elements:
            self.check_elements(numbers)
            factory = self._engine_factory
            if factory is None:
                from . import _core

                factory = _core.LoupEngine
            if self.bundle is not None and set(numbers) <= self._bundle_elements:
                bundle, elements = self.bundle, sorted(self._bundle_elements)
            else:
                ensure_bundle = self._ensure_bundle
                if ensure_bundle is None:
                    from . import bundles

                    ensure_bundle = bundles.ensure_bundle
                # Elements seen before stay in the bundle, so going back to an earlier structure exports nothing.
                elements = sorted(self._bundle_elements | set(numbers))
                bundle = ensure_bundle(self.path, elements, head=self.head, charge=self.charge,
                                       spin_multiplicity=self.spin_multiplicity, environ=self._environ)
            self.engine = self._system = None                       # free the old engine before the next is made
            self.engine, self.bundle = factory(bundle, device_id=self.device), bundle
            self._bundle_elements = frozenset(elements)
        elif self.engine is None and self.bundle is not None:
            factory = self._engine_factory
            if factory is None:
                from . import _core

                factory = _core.LoupEngine
            self.engine = factory(self.bundle, device_id=self.device)
        self._system = None
        self.engine.set_system(atoms.numbers, atoms.get_masses(), skin=float(skin))
        self._system = system
        self._ext_field_dirty = self._ext_field is not None
        return self.engine

    def evaluate(self, atoms, stress=False, skin=0.5):
        """``(energy in eV, forces in eV/A, stress)`` of ``atoms``; the stress (3x3, eV/A^3) is ``None`` unless
        ``stress=True``."""
        engine = self.engine_for(atoms, skin)
        if self._ext_field_dirty and self._ext_field is not None:
            engine.set_external_field(*self._ext_field)
            self._ext_field_dirty = False
        return engine.evaluate(atoms.positions, atoms.cell.array, compute_stress=bool(stress))

    def get_charges(self):
        """Zero-extra-pass readout of the final atomic multipoles ``[n_atoms, 4]`` as ``(q, p_x, p_y, p_z)``
        in ``e`` and ``e A`` from the last MACE-POLAR-1 evaluation."""
        if self.engine is None:
            raise BackendError("no evaluation has run on this ForceField yet", call="loup_get_charges")
        return self.engine.get_charges()

    def set_external_field(self, phi_ext, grad_phi_ext=None, hess_phi_ext=None):
        """Set an inhomogeneous external electrostatic potential and field ``(phi_ext [N, 2], grad_phi_ext [N, 2, 3],
        hess_phi_ext [N, 2, 6] or None)`` in ``(V, V/A, V/A^2)`` for MACE-POLAR-1 evaluations. Passing ``None`` clears
        the field. May be called either before or after the first :meth:`evaluate`."""
        import numpy as np

        if phi_ext is None:
            self.clear_external_field()
            return
        if grad_phi_ext is None:
            raise InputError("grad_phi_ext must be provided when phi_ext is set")
        phi = np.ascontiguousarray(phi_ext, dtype=np.float64)
        if phi.ndim != 2 or phi.shape[1] != 2:
            raise InputError(f"phi_ext has shape {phi.shape}, expected (n_atoms, 2)")
        n = phi.shape[0]
        grad = np.ascontiguousarray(grad_phi_ext, dtype=np.float64)
        if grad.shape != (n, 2, 3):
            raise InputError(f"grad_phi_ext has shape {grad.shape}, expected ({n}, 2, 3)")
        hess = None
        if hess_phi_ext is not None:
            hess = np.ascontiguousarray(hess_phi_ext, dtype=np.float64)
            if hess.shape != (n, 2, 6):
                raise InputError(f"hess_phi_ext has shape {hess.shape}, expected ({n}, 2, 6)")
        self._ext_field = (phi, grad, hess)
        if self.engine is not None and self._system is not None and len(self._system[0]) == n:
            self.engine.set_external_field(phi, grad, hess)
            self._ext_field_dirty = False
        else:
            self._ext_field_dirty = True

    def clear_external_field(self):
        """Clear any active external electrostatic field and restore the zero-overhead default path."""
        had_field = self._ext_field is not None
        self._ext_field = None
        self._ext_field_dirty = False
        if self.engine is not None and (had_field or self.engine.info().has_long_range):
            self.engine.clear_external_field()

    def get_external_field_adjoint(self):
        """Exact total energy derivatives ``(dE/dphi_ext [N, 2], dE/dgrad_phi_ext [N, 2, 3])`` in ``e`` and ``e A``
        from the last MACE-POLAR-1 evaluation with an external field active."""
        if self.engine is None:
            raise BackendError("no evaluation has run on this ForceField yet",
                               call="loup_get_external_field_adjoint")
        return self.engine.get_external_field_adjoint()

    def evaluate_per_atom(self, atoms, stress=False, skin=0.5):
        """``(energy, forces, stress, energies)``: as ``evaluate``, plus each atom's energy in eV (its MACE node
        energy and its E0; they sum to the energy). Generic kernels and short-range models only: the library
        refuses the others."""
        engine = self.engine_for(atoms, skin)
        return engine.evaluate_per_atom(atoms.positions, atoms.cell.array, compute_stress=bool(stress))

    def features(self, atoms, skin=0.5, per_layer=False):
        """Per-atom node features of ``atoms``, ``[n_atoms, width]``: every layer's invariant (l = 0) node features,
        layer 0's columns first, as mace-torch's ``MACECalculator.get_descriptors(atoms, invariants_only=True)``.
        ``per_layer=True`` returns one ``[n_atoms, width_t]`` array per layer instead. Generic MACE models without long
        range: the library refuses the ILMLIP students and MACE-POLAR-1. The engine's device forces are stale
        afterwards (the next ``evaluate`` computes them)."""
        import numpy as np

        engine = self.engine_for(atoms, skin)
        feats = engine.evaluate_features(atoms.positions, atoms.cell.array)
        if not per_layer:
            return feats
        bounds = np.cumsum([0] + list(engine.feature_widths()))
        if bounds[-1] != feats.shape[1]:
            raise BackendError(f"the layers' feature widths add up to {bounds[-1]}, the features have {feats.shape[1]}",
                               call="loup_feature_width")
        return [feats[:, a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def load(model, head=None, *, checkpoint=None, sha256=None, trusted=False, download=False, charge=None,
         spin_multiplicity=None, device=0, precision="float32", engine_factory=None, ensure_bundle=None, probe=None,
         environ=None) -> ForceField:
    """``ff = lm.load("omat0-medium")``: find the model's file, apply the trust rule and return its ``ForceField``.

    - ``model``: a label (``loupmd models`` lists them), a checkpoint path or a URL; ``head`` for a multi-head
      model (there is no default head);
    - ``checkpoint``: the file of a label, when it is not in ``$LOUPMD_MODELS`` or the cache; ``download=True``
      fetches a label's file when it is missing;
    - ``sha256`` or ``trusted=True``: needed for a file that is not in the label table, because a checkpoint is a
      pickle and runs code when it is exported;
    - ``charge``, ``spin_multiplicity``: total charge and spin of the cell for models that take them (OMOL-0, POLAR-1);
    - ``device``: the GPU index;
    - ``precision``: ``"float32"``, the only one: float64 forces are cut (PLAN.md A3) and refused.

    Nothing is exported and no engine is made here. ``engine_factory``, ``ensure_bundle`` and ``probe`` replace the
    engine, the exporter and the checkpoint reader (tests).
    """
    if precision == "float64":
        raise PlanRefused("precision='float64': float64 forces are not in LoupMD",
                          why="they were cut from the release (PLAN.md decision A3); LoupMD computes forces in "
                              "float32 with float64 accumulation, checked against MACE float64",
                          next_step="Use precision='float32' (the default): every supported model passes the 3x "
                                    "float32-vs-float64 gate (loupmd validate --model LABEL). For float64 reference "
                                    "values run MACE itself: mace.calculators.MACECalculator(..., "
                                    "default_dtype='float64').")
    if precision != "float32":
        raise InputError(f"precision={precision!r} is not 'float32'")
    resolved, digest, _ = models.trusted_checkpoint(model, head, checkpoint=checkpoint, sha256=sha256,
                                                    trusted=trusted, download=download, environ=environ)
    return ForceField(resolved, digest, head=head, charge=charge, spin_multiplicity=spin_multiplicity, device=device,
                      engine_factory=engine_factory, ensure_bundle=ensure_bundle, probe=probe, environ=environ)
