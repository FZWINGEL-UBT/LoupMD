"""The synthetic twin of a campaign (plan section 9): the loop's back ends in numpy, where the truth is known.

- "DFT" is an analytic embedded-atom potential on a binary FCC alloy (``Potential``).
- The zero-shot "teacher" is a perturbed copy: its pair terms are off by a per cent or two, and it carries a
  many-body bias ``kappa (rho - rho_ref)^4`` that is small for thermal moves about the lattice and large next to
  a divacancy or in a strained cell: the foundation model's error, largest where its training data were thin.
- A teacher fine-tune adds a linear correction on fixed radial and density features (``Basis``), fitted by ridge
  regression towards zero (the anchor to the foundation). Its features can represent the bias, so labels where
  the bias is large fix it, as a fine-tuned foundation model would; its fold members give the committee spread.
- The "student" is a smaller linear model of the same kind trained from scratch on teacher labels and DFT
  frames; its capacity (the speed preset) sets its floor against the teacher.
- Frames come from correlated random walks about the lattice sites (one per trajectory), with a divacancy in
  some trajectories and a strained, hotter margin stratum.

What a model needs of a frame (neighbour lists, true and zero-shot labels, the foundation features of every
atom) is computed when the world is made; design matrices on first use. A round then costs milliseconds.
Frames carry ``info["twin_index"]``, their row in the world.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from scipy import sparse

from .frames import Prediction, tag

SPECIES = (28, 29)          # two species of an FCC alloy (labelled Ni and Cu; any pair would do)
A_LAT = 3.60                # A
R_NN = A_LAT / np.sqrt(2.0)
RC = 5.0                    # A, cutoff of every term
POLY_CENTER = 3.4           # a per-species density near the lattice's (the polynomial features are centred on it)


def _fcut(r, rc=RC):
    x = r / rc
    c = (1.0 - x * x) ** 2
    dc = -4.0 * x * (1.0 - x * x) / rc
    return c, dc


@dataclass
class Neigh:
    n: int
    sp: np.ndarray          # species index per atom (0 or 1)
    i: np.ndarray
    j: np.ndarray
    r: np.ndarray
    u: np.ndarray           # unit vectors from i to j
    S: sparse.csr_matrix    # n x m: +1 at j, -1 at i (gradient of pair distances)
    I: sparse.csr_matrix    # n x m: 1 at i (sums over an atom's pairs)

    @classmethod
    def of(cls, atoms: Atoms) -> "Neigh":
        i, j, d, D = neighbor_list("ijdD", atoms, RC)
        sp = np.searchsorted(SPECIES, atoms.numbers)
        m, n = len(i), len(atoms)
        ar = np.arange(m)
        S = sparse.csr_matrix((np.concatenate([np.ones(m), -np.ones(m)]), (np.concatenate([j, i]),
                                                                            np.concatenate([ar, ar]))), shape=(n, m))
        I = sparse.csr_matrix((np.ones(m), (i, ar)), shape=(n, m))
        return cls(n, sp, i, j, d, D / d[:, None], S, I)

    def grad(self, w: np.ndarray) -> np.ndarray:
        """Gradient (n, 3) of a sum whose pair terms have derivative ``w`` (m,) with respect to r; with ``w`` of
        shape (m, P) the gradients of P such sums, (n, P, 3)."""
        if w.ndim == 1:
            return self.S @ (w[:, None] * self.u)
        m, P = w.shape
        return (self.S @ (w[:, :, None] * self.u[:, None, :]).reshape(m, P * 3)).reshape(self.n, P, 3)


@dataclass
class Potential:
    """Embedded-atom energy: pair Morse terms, a square-root embedding of a density, and an optional bias
    ``kappa (rho - rho_ref)^4``."""

    morse_D: np.ndarray = field(default_factory=lambda: np.array([[0.40, 0.36], [0.36, 0.33]]))   # eV
    morse_alpha: np.ndarray = field(default_factory=lambda: np.full((2, 2), 1.6))                  # 1/A
    morse_r0: np.ndarray = field(default_factory=lambda: np.array([[2.62, 2.64], [2.64, 2.66]]))    # A
    embed_A: np.ndarray = field(default_factory=lambda: np.array([1.10, 1.00]))                    # eV
    dens_c: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.9]))
    dens_beta: float = 1.5
    bias_kappa: np.ndarray = field(default_factory=lambda: np.zeros(2))                            # eV
    bias_rho_ref: float = 0.0

    def density(self, nb: Neigh):
        f, df = _fcut(nb.r)
        e = np.exp(-self.dens_beta * (nb.r - R_NN))
        c = self.dens_c[nb.sp[nb.j]]
        rho = np.bincount(nb.i, weights=c * e * f, minlength=nb.n)
        return rho, c * (-self.dens_beta * e * f + e * df)

    def evaluate(self, nb: Neigh) -> tuple[float, np.ndarray, np.ndarray]:
        """(energy, forces (n, 3), per-atom energies)."""
        a, b = nb.sp[nb.i], nb.sp[nb.j]
        D, al, r0 = self.morse_D[a, b], self.morse_alpha[a, b], self.morse_r0[a, b]
        f, df = _fcut(nb.r)
        x = np.exp(-al * (nb.r - r0))
        phi0 = D * (x * x - 2.0 * x)
        dphi0 = D * (-2.0 * al * x * x + 2.0 * al * x)
        phi, dphi = phi0 * f, dphi0 * f + phi0 * df
        rho, dc = self.density(nb)
        A = self.embed_A[nb.sp]
        rho_s = np.maximum(rho, 1e-12)
        k = self.bias_kappa[nb.sp]
        dr = rho - self.bias_rho_ref
        e_atom = 0.5 * np.bincount(nb.i, weights=phi, minlength=nb.n) - A * np.sqrt(rho_s) + k * dr ** 4
        demb = -0.5 * A / np.sqrt(rho_s) + 4.0 * k * dr ** 3
        forces = -nb.grad(0.5 * dphi + demb[nb.i] * dc)
        return float(e_atom.sum()), forces, e_atom


def _monomials(degree: int) -> list[tuple[int, int]]:
    return [(a, d - a) for d in range(1, degree + 1) for a in range(d, -1, -1)]


@dataclass(frozen=True)
class Basis:
    """Linear model on per-atom features, one block of parameters per centre species:

    - pair sums of radial Gaussians per neighbour species (``centers``, ``width``);
    - densities ``sum_j exp(-beta (r - r_nn)) f_c`` per neighbour species, linear for each of ``betas``;
    - all monomials up to ``degree`` in the two per-species densities at ``poly_beta`` (global terms);
    - Gaussian bumps of width ``bump_width`` at ``bumps`` in the weighted density ``c0 x0 + c1 x1`` at
      ``poly_beta`` (local terms: a bump is fixed only by labels whose atoms reach its density);
    - a constant per atom (E0).
    """

    centers: tuple[float, ...]
    width: float
    betas: tuple[float, ...]
    poly_beta: float
    degree: int
    bumps: tuple[float, ...] = ()
    bump_width: float = 0.3
    bump_weights: tuple[float, float] = (1.0, 0.9)

    @property
    def monomials(self) -> list[tuple[int, int]]:
        return _monomials(self.degree)

    @property
    def per_species(self) -> int:
        return 2 * len(self.centers) + 2 * len(self.betas) + len(self.monomials) + len(self.bumps) + 1

    @property
    def size(self) -> int:
        return 2 * self.per_species

    def _by_neighbour(self, nb: Neigh, v: np.ndarray) -> np.ndarray:
        """(m, K) pair values -> (m, 2K), in the block of the neighbour's species."""
        m, K = v.shape
        out = np.zeros((m, 2 * K))
        t = nb.sp[nb.j]
        out[t == 0, :K] = v[t == 0]
        out[t == 1, K:] = v[t == 1]
        return out

    def _pair_values(self, nb: Neigh, betas):
        f, df = _fcut(nb.r)
        mu = np.asarray(self.centers)[None, :]
        z = (nb.r[:, None] - mu) / self.width
        g0 = np.exp(-z * z)
        g, dg = g0 * f[:, None], g0 * (-2.0 * z / self.width) * f[:, None] + g0 * df[:, None]
        be = np.asarray(betas, dtype=float)[None, :]
        e = np.exp(-be * (nb.r[:, None] - R_NN))
        h, dh = e * f[:, None], -be * e * f[:, None] + e * df[:, None]
        return g, dg, h, dh

    def atom_features(self, nb: Neigh) -> np.ndarray:
        """Per-atom radial pair sums and densities (n, 2K + 2 + 2M): the label-free features of an atom."""
        g, _, h, _ = self._pair_values(nb, (self.poly_beta,) + tuple(self.betas))
        return np.asarray(nb.I @ np.concatenate([self._by_neighbour(nb, g), self._by_neighbour(nb, h)], axis=1))

    def design(self, nb: Neigh) -> tuple[np.ndarray, np.ndarray]:
        """(XE (P,), XF (3n, P)): energy = XE @ theta, forces = (XF @ theta).reshape(n, 3)."""
        g, dg, h, dh = self._pair_values(nb, (self.poly_beta,) + tuple(self.betas))
        Gp, dGp = self._by_neighbour(nb, g), self._by_neighbour(nb, dg)
        Hp, dHp = self._by_neighbour(nb, h), self._by_neighbour(nb, dh)
        K = len(self.centers)
        nb_ = 1 + len(self.betas)
        G = np.asarray(nb.I @ Gp)                            # (n, 2K)
        Dn = np.asarray(nb.I @ Hp)                           # (n, 2 nb_): species-0 block, then species-1 block
        x0, x1 = Dn[:, 0], Dn[:, nb_]                        # the two densities at poly_beta
        dh0 = dHp[:, 0]                                      # pair derivative, nonzero for neighbour species 0
        dh1 = dHp[:, nb_]
        lin_idx = [k for k in range(2 * nb_) if k % nb_ != 0]   # linear densities at the other betas
        vals = [G, Dn[:, lin_idx]]
        w_pair = [dGp, dHp[:, lin_idx]]
        if self.bumps:
            c0, c1 = self.bump_weights
            s = c0 * x0 + c1 * x1
            mu = np.asarray(self.bumps)[None, :]
            z = (s[:, None] - mu) / self.bump_width
            bv = np.exp(-z * z)                               # (n, nbumps)
            dbv = (bv * (-2.0 * z / self.bump_width))[nb.i]   # d bump / d s at the centre atom, per pair
            vals.append(bv)
            w_pair.append(dbv * (c0 * dh0 + c1 * dh1)[:, None])
        mons = self.monomials
        if mons:
            x0, x1 = x0 - POLY_CENTER, x1 - POLY_CENTER      # centred: the monomials stay of order one
            xi0, xi1 = x0[nb.i], x1[nb.i]
            vals.append(np.stack([x0 ** a * x1 ** b for a, b in mons], axis=1))
            w_pair.append(np.stack([(a * xi0 ** max(a - 1, 0) * xi1 ** b) * dh0
                                    + (b * xi0 ** a * xi1 ** max(b - 1, 0)) * dh1 for a, b in mons], axis=1))
        vals.append(np.ones((nb.n, 1)))
        w_pair.append(np.zeros((len(nb.r), 1)))
        B = np.concatenate(vals, axis=1)
        W = np.concatenate(w_pair, axis=1)
        Ps = self.per_species
        assert B.shape[1] == Ps and K >= 1
        XE = np.zeros(2 * Ps)
        Wfull = np.zeros((len(nb.r), 2 * Ps))
        si = nb.sp[nb.i]
        for s in (0, 1):
            XE[s * Ps:(s + 1) * Ps] = B[nb.sp == s].sum(axis=0)
            Wfull[si == s, s * Ps:(s + 1) * Ps] = W[si == s]
        XF = -nb.grad(Wfull)                                 # (n, P, 3)
        return XE, XF.transpose(0, 2, 1).reshape(3 * nb.n, 2 * Ps)


TEACHER_BASIS = Basis(centers=tuple(np.linspace(1.9, 4.8, 8)), width=0.45, betas=(3.0,), poly_beta=1.5, degree=1,
                      bumps=tuple(np.round(np.arange(4.4, 8.41, 0.25), 3)), bump_width=0.25)
STUDENT_PRESETS = {
    "fast50": Basis(centers=tuple(np.linspace(2.0, 4.6, 4)), width=0.7, betas=(), poly_beta=1.0, degree=2),
    "balanced": Basis(centers=tuple(np.linspace(1.9, 4.8, 6)), width=0.55, betas=(3.0,), poly_beta=1.2, degree=3),
    "accurate": Basis(centers=tuple(np.linspace(1.9, 4.8, 8)), width=0.45, betas=(3.0,), poly_beta=1.5, degree=4),
}
PRESET_ORDER = ("fast50", "balanced", "accurate")


def zero_shot_teacher(truth: Potential, rho_ref: float, kappa=(0.05, 0.06)) -> Potential:
    """The truth with pair terms a per cent or two off and the many-body bias."""
    return Potential(morse_D=truth.morse_D * np.array([[1.015, 0.99], [0.99, 1.01]]),
                     morse_alpha=truth.morse_alpha * 1.004, morse_r0=truth.morse_r0 + 0.004,
                     embed_A=truth.embed_A * np.array([0.997, 1.003]), dens_c=truth.dens_c, dens_beta=truth.dens_beta,
                     bias_kappa=np.asarray(kappa, dtype=float), bias_rho_ref=rho_ref)


@dataclass
class WorldConfig:
    reps: int = 2                    # FCC conventional cell repeated reps^3 times (32 atoms at 2)
    prod_traj: int = 32
    margin_traj: int = 8
    frames_per_traj: int = 25
    test_traj: int = 10              # frozen test: production trajectories of their own
    test_frames_per_traj: int = 5
    eval_traj: int = 20              # bench only: a large independent production set (the "true" error)
    eval_frames_per_traj: int = 15
    divacancy_prob: float = 0.12
    sigma_prod: float = 0.05         # A, thermal displacement in production
    sigma_margin: float = 0.07
    margin_strain: float = 0.015
    ar: float = 0.6                  # correlation of successive frames of a trajectory
    kappa: tuple[float, float] = (0.05, 0.06)
    seed: int = 0


class World:
    """All frames of a twin campaign (see the module docstring). ``index[split]`` lists the frames of the
    ``pool`` (selectable), the frozen ``test`` and the bench's ``eval`` set."""

    def __init__(self, cfg: WorldConfig | None = None):
        self.cfg = cfg = cfg or WorldConfig()
        rng = np.random.default_rng(cfg.seed)
        self.truth = Potential()
        self.frames: list[Atoms] = []
        self.split: list[str] = []
        specs = ([("pool", "production", t) for t in range(cfg.prod_traj)]
                 + [("pool", "margin", t) for t in range(cfg.margin_traj)]
                 + [("test", "production", t) for t in range(cfg.test_traj)]
                 + [("eval", "production", t) for t in range(cfg.eval_traj)])
        for split, stratum, t in specs:
            nfr = {"pool": cfg.frames_per_traj, "test": cfg.test_frames_per_traj,
                   "eval": cfg.eval_frames_per_traj}[split]
            for a in self._trajectory(rng, f"{split}-{stratum}-{t}", stratum, nfr):
                self.frames.append(a)
                self.split.append(split)
        self.neigh = [Neigh.of(a) for a in self.frames]
        perfect = self._lattice(np.random.default_rng(1), 0.5)
        rho_p, _ = self.truth.density(Neigh.of(perfect))
        self.rho_ref = float(np.mean(rho_p))
        self.teacher0 = zero_shot_teacher(self.truth, self.rho_ref, cfg.kappa)
        n = len(self.frames)
        self.E, self.E0 = np.zeros(n), np.zeros(n)
        self.F, self.F0, self.H = [], [], []
        for k, (a, nb) in enumerate(zip(self.frames, self.neigh)):
            self.E[k], f, _ = self.truth.evaluate(nb)
            self.E0[k], f0, _ = self.teacher0.evaluate(nb)
            self.F.append(f)
            self.F0.append(f0)
            self.H.append(TEACHER_BASIS.atom_features(nb))
            a.info["twin_index"] = k
        self._designs: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        self.index = {"pool": [], "test": [], "eval": []}
        for k, s in enumerate(self.split):
            self.index[s].append(k)

    def subset(self, split: str) -> list[Atoms]:
        return [self.frames[k] for k in self.index[split]]

    def design(self, kind: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Design matrices of frame ``k`` for ``"teacher"`` or a student preset (made on first use)."""
        cache = self._designs.setdefault(kind, {})
        if k not in cache:
            basis = TEACHER_BASIS if kind == "teacher" else STUDENT_PRESETS[kind]
            cache[k] = basis.design(self.neigh[k])
        return cache[k]

    # ---- frames
    def _lattice(self, rng, x_cu):
        from ase.build import bulk
        a = bulk("Ni", "fcc", a=A_LAT, cubic=True).repeat((self.cfg.reps,) * 3)
        a.numbers = np.where(rng.random(len(a)) < x_cu, SPECIES[1], SPECIES[0])
        return a

    def _trajectory(self, rng, tid, stratum, nfr):
        cfg = self.cfg
        base = self._lattice(rng, rng.uniform(0.3, 0.7))
        if rng.random() < cfg.divacancy_prob:
            v = int(rng.integers(len(base)))
            d = np.linalg.norm(base.get_distances(v, range(len(base)), mic=True)[None, :], axis=0)
            nn = [k for k in np.argsort(d) if k != v][0]
            del base[sorted([v, int(nn)], reverse=True)]
        sigma, cond = cfg.sigma_prod, "T1"
        if stratum == "margin":
            sigma = cfg.sigma_margin
            s = 1.0 + cfg.margin_strain * rng.choice([-1.0, 1.0])
            base.set_cell(base.cell.array * s, scale_atoms=True)
            cond = f"T1.4_s{s:.3f}"
        x = rng.normal(0.0, sigma, size=(len(base), 3))
        out = []
        for t in range(nfr):
            x = cfg.ar * x + np.sqrt(1.0 - cfg.ar ** 2) * rng.normal(0.0, sigma, size=x.shape)
            a = base.copy()
            a.positions = base.positions + x - x.mean(axis=0)
            out.append(tag(a, trajectory_id=tid, stratum=stratum, condition=cond, time=t))
        return out

    # ---- labels and features
    def truth_prediction(self, k: int) -> Prediction:
        return Prediction(float(self.E[k]), self.F[k].copy())

    def label_fn(self):
        """``fn(atoms, attempt) -> Prediction``: the analytic "DFT" for a ``FunctionLabeller``."""
        def fn(atoms, attempt):
            k = atoms.info.get("twin_index")
            if k is not None and np.array_equal(atoms.positions, self.frames[int(k)].positions):
                return self.truth_prediction(int(k))
            e, f, _ = self.truth.evaluate(Neigh.of(atoms))
            return Prediction(e, f)
        return fn

    def features(self, frames: Sequence[Atoms]) -> list[np.ndarray]:
        """The foundation features of every atom (label-free, the same in every round)."""
        return [self.H[int(a.info["twin_index"])] for a in frames]


@dataclass
class LinearModel:
    """``baseline`` (the zero-shot teacher, or nothing) plus ``theta`` on a basis's design matrices."""

    world: World
    theta: np.ndarray
    design: str                     # "teacher" or a student preset
    baseline: bool

    def predict(self, frames: Sequence[Atoms]) -> list[Prediction]:
        out = []
        for a in frames:
            k = int(a.info["twin_index"])
            XE, XF = self.world.design(self.design, k)
            e = float(XE @ self.theta)
            f = (XF @ self.theta).reshape(-1, 3)
            if self.baseline:
                e += self.world.E0[k]
                f = f + self.world.F0[k]
            out.append(Prediction(e, f))
        return out


def fit_linear(world: World, frames: Sequence[Atoms], weights: Sequence[float], *, design: str, baseline: bool,
               ridge: float, energy_weight: float = 1.0) -> LinearModel:
    """Weighted ridge fit of ``theta`` to the frames' ``REF_*`` labels (less the baseline when there is one):
    sum_f w_f [energy_weight (dE_f / n_f)^2 + sum_i |dF_i|^2 / (3 n_f)] + ridge |theta|^2. Energies enter per
    atom and forces per component, so a frame counts once whatever its size."""
    P = (TEACHER_BASIS if design == "teacher" else STUDENT_PRESETS[design]).size
    A = ridge * np.eye(P)
    rhs = np.zeros(P)
    for a, w in zip(frames, weights):
        if w <= 0:
            continue
        k = int(a.info["twin_index"])
        XE, XF = world.design(design, k)
        n = len(a)
        e = float(a.info["REF_energy"])
        f = np.asarray(a.arrays["REF_forces"]).reshape(-1)
        if baseline:
            e -= world.E0[k]
            f = f - world.F0[k].reshape(-1)
        we, wf = w * energy_weight / n ** 2, w / (3.0 * n)
        A += we * np.outer(XE, XE) + wf * (XF.T @ XF)
        rhs += we * XE * e + wf * (XF.T @ f)
    return LinearModel(world, np.linalg.solve(A, rhs), design, baseline)


class TwinTeacherTrainer:
    """Teacher updates of the twin: always from the zero-shot teacher (theta = 0), never from the last fit."""

    def __init__(self, world: World, ridge: float = 1e-3):
        self.world = world
        self.ridge = ridge

    def zero_shot(self):
        return LinearModel(self.world, np.zeros(TEACHER_BASIS.size), "teacher", True)

    def fit(self, frames: Sequence[Atoms], weights: Sequence[float] | None = None):
        w = np.ones(len(frames)) if weights is None else np.asarray(weights, dtype=float)
        return fit_linear(self.world, frames, w, design="teacher", baseline=True, ridge=self.ridge)


class TwinStudentTrainer:
    """Student updates of the twin: from scratch on the given frames and weights, at a speed preset."""

    presets = PRESET_ORDER

    def __init__(self, world: World, ridge: float = 1e-4):
        self.world = world
        self.ridge = ridge

    def fit(self, frames: Sequence[Atoms], weights: Sequence[float], preset: str = "fast50"):
        return fit_linear(self.world, frames, weights, design=preset, baseline=False, ridge=self.ridge)
