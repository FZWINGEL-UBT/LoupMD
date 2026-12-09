"""Exploration (plan 5.2): the student's own MD through the strata, in DFT-sized cells.

``EngineExplorer`` runs the student bundle in the engine's block loop (``set_system``, ``set_state``,
``run_langevin``, ``get_state``): per structure and condition, several independent trajectories with snapshots
``steps_between`` steps apart after an equilibration. Each snapshot is tagged (``frames.tag``) with its
trajectory, stratum, condition and time. The engine is the student force field's ``engine_for`` (a
``teacher.BundleModel`` or a bundle path); ``engine_factory(bundle)`` replaces it (the CPU tests pass a numpy
stand-in).

``PoolExplorer`` returns a fixed pool (replay: the pool does not change between rounds).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from ase import Atoms

from .frames import tag


@dataclass
class Condition:
    name: str
    stratum: str = "production"
    temp_k: float = 300.0
    strain: float = 1.0               # isotropic scale of the cell
    trajectories: int = 4
    frames: int = 16
    steps_between: int = 40           # about one force-correlation time
    equilibrate: int = 400
    dt_fs: float = 1.0
    friction_per_fs: float = 0.01


class PoolExplorer:
    def __init__(self, frames: Sequence[Atoms]):
        self.frames = list(frames)

    def __call__(self, round_: int, student=None) -> list[Atoms]:
        return list(self.frames)


class EngineExplorer:
    def __init__(self, structures: Sequence[Atoms], conditions: Sequence[Condition], *,
                 engine_factory: Callable | None = None, device: int = 0, seed: int = 0, skin: float = 0.5):
        self.structures = [s.copy() for s in structures]
        self.conditions = list(conditions)
        self.engine_factory = engine_factory
        self.device, self.seed, self.skin = device, seed, skin

    def _engine(self, student, atoms: Atoms):
        """An engine with ``atoms``' system set: the factory's, or the student force field's ``engine_for``."""
        if self.engine_factory is not None:
            eng = self.engine_factory(getattr(student, "bundle", student))
            eng.set_system(atoms.numbers, atoms.get_masses(), skin=self.skin)
            return eng
        if hasattr(student, "forcefield"):
            ff = student.forcefield()
        else:
            import loupmd
            ff = loupmd.load(str(student), trusted=True, device=self.device)
        from .teacher import reset_system
        reset_system(ff)                         # each trajectory sets its system: a strained cell is a new cell
        return ff.engine_for(atoms, skin=self.skin)

    def __call__(self, round_: int, student) -> list[Atoms]:
        out = []
        for si, base in enumerate(self.structures):
            for cond in self.conditions:
                cell0 = base.copy()
                if abs(cond.strain - 1.0) > 1e-12:
                    cell0.set_cell(cell0.cell.array * cond.strain, scale_atoms=True)
                for t in range(cond.trajectories):
                    seed = int(self.seed + 7919 * round_ + 104729 * si + 1299709 * t) % (2 ** 31)
                    rng = np.random.default_rng(seed)
                    eng = self._engine(student, cell0)
                    eng.set_state(cell0.positions, np.zeros_like(cell0.positions), cell0.cell.array)
                    if cond.equilibrate:
                        eng.run_langevin(cond.equilibrate, dt_fs=cond.dt_fs, temp_k=cond.temp_k,
                                         friction_per_fs=cond.friction_per_fs, seed=int(rng.integers(2 ** 31)))
                    tid = f"r{round_}-{cond.name}-s{si}-t{t}"
                    for k in range(cond.frames):
                        eng.run_langevin(cond.steps_between, dt_fs=cond.dt_fs, temp_k=cond.temp_k,
                                         friction_per_fs=cond.friction_per_fs, seed=int(rng.integers(2 ** 31)))
                        pos = eng.get_state()[0]
                        snap = cell0.copy()
                        snap.set_positions(np.asarray(pos))
                        out.append(tag(snap, trajectory_id=tid, stratum=cond.stratum, condition=cond.name, time=k))
                    del eng
        return out
