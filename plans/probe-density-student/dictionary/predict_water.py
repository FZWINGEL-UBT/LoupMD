"""Standalone NumPy energy, conservative forces and potential stress for the sparse water dictionary."""
from itertools import combinations
from math import factorial
from pathlib import Path
import argparse
import json
import re
import numpy as np


def cutoff(radius, onset, stop):
    t = np.clip((radius - onset) / (stop - onset), 0.0, 1.0)
    value = 1 - t**3 * (10 - 15*t + 6*t*t)
    deriv = -30*t*t * (1-t)**2 / (stop - onset)
    return value, deriv


def add_edge_gradients(forces, virial, i, j, delta, grad):
    np.add.at(forces, i, grad)
    np.add.at(forces, j, -grad)
    virial += delta.T @ grad


def pair_and_bend(types, i, j, delta, radius, coefficients):
    natoms = len(types)
    forces = np.zeros((natoms, 3))
    virial = np.zeros((3, 3))
    energy = 0.0
    oxygen_i, oxygen_j = types[i] == 1, types[j] == 1
    entries = [(oxygen_i & oxygen_j, 2.10), (oxygen_i ^ oxygen_j, 1.28), (~oxygen_i & ~oxygen_j, 1.15)]
    for pair, (mask, first_center) in enumerate(entries):
        keep = mask & (radius < 4.4)
        dr, r = delta[keep], radius[keep]
        switch, switch_prime = cutoff(r, 3.75, 4.4)
        diff = r[:, None] - np.linspace(first_center, 4.35, 10)
        values = np.exp(-0.5 * (diff / 0.25)**2)
        weights = coefficients[10*pair:10*(pair+1)]
        phi = values @ weights
        phi_prime = (-diff * values / 0.25**2) @ weights
        energy += switch @ phi
        grad = dr * ((switch_prime * phi + switch * phi_prime) / r)[:, None]
        add_edge_gradients(forces, virial, i[keep], j[keep], dr, grad)

    keep = (oxygen_i ^ oxygen_j) & (radius < 1.48)
    o = np.where(oxygen_i[keep], i[keep], j[keep])
    h = np.where(oxygen_i[keep], j[keep], i[keep])
    signs = np.where(oxygen_i[keep], 1, -1)
    order = np.argsort(o, kind="stable")
    o, h, r = o[order], h[order], radius[keep][order]
    dr = (delta[keep] * signs[:, None])[order]
    unit = dr / r[:, None]
    gate, dg = cutoff(r, 1.18, 1.48)
    x = 8 * (r - 0.97)
    powers = np.arange(1, 5)
    phi = (x[:, None]**powers) @ coefficients[30:34]
    dphi = (8 * powers * x[:, None]**(powers-1)) @ coefficients[30:34]
    energy += gate @ phi
    add_edge_gradients(forces, virial, o, h, dr, unit * (dg*phi + gate*dphi)[:, None])
    counts = np.bincount(o, minlength=natoms)
    starts = np.cumsum(counts) - counts
    w = coefficients[34:44]
    for slot_a, slot_b in combinations(range(counts.max(initial=0)), 2):
        receivers = np.flatnonzero(counts > slot_b)
        a, b = starts[receivers] + slot_a, starts[receivers] + slot_b
        u, v = x[a], x[b]
        cos_angle = np.einsum("ic,ic->i", unit[a], unit[b])
        t = 3 * (cos_angle + 0.25)
        basis = np.stack((t, t**2, t**3, t**4, t*(u+v), t*t*(u+v),
                          t*(u*u+v*v), t*u*v, u*v, u*u*v*v), axis=1)
        value = basis @ w
        dt = (w[0] + 2*w[1]*t + 3*w[2]*t*t + 4*w[3]*t**3 + (w[4]+2*w[5]*t)*(u+v)
              + w[6]*(u*u+v*v) + w[7]*u*v)
        common = w[4]*t + w[5]*t*t
        du = common + 2*w[6]*t*u + (w[7]*t+w[8])*v + 2*w[9]*u*v*v
        dv = common + 2*w[6]*t*v + (w[7]*t+w[8])*u + 2*w[9]*v*u*u
        both = gate[a] * gate[b]
        energy += both @ value
        for arm, other, derivative in ((a, b, du), (b, a, dv)):
            angular = 3 * (unit[other] - cos_angle[:, None]*unit[arm]) / r[arm, None]
            radial = dg[arm]*gate[other]*value + both*8*derivative
            grad = radial[:, None]*unit[arm] + (both*dt)[:, None]*angular
            add_edge_gradients(forces, virial, receivers, h[arm], dr[arm], grad)
    return energy, forces, virial


def tensor_components(unit, degree):
    # This normalization gives Y_l(u).Y_l(v) = (u.v)^l.
    values, derivatives = [], []
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            powers = np.array([a, b, degree-a-b])
            mult = np.sqrt(factorial(degree) / np.prod([factorial(p) for p in powers]))
            values.append(mult * np.prod(unit**powers, axis=1))
            partial = np.zeros_like(unit)
            for k, power in enumerate(powers):
                if power > 0:
                    lower = powers.copy()
                    lower[k] -= 1
                    partial[:, k] = mult * power * np.prod(unit**lower, axis=1)
            derivatives.append(partial)
    return np.stack(values, axis=1), np.stack(derivatives, axis=1)


class WaterDictionary:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.nr = int(data["nr"])
            self.max_degree = int(data["lmax"])
            self.radius = float(data["rc"])
            self.base = data["base"].copy()
            self.bias = float(data["bias"])
            self.parents = data["parents"].astype(int)
            self.a, self.b = np.triu_indices(2*self.nr)
            self.qa, self.qb = np.triu_indices(self.parents.shape[1])
            dim = (self.max_degree + 1) * len(self.a)
            coef = np.zeros(2 * (dim + len(self.qa)))
            coef[data["indices"].astype(int)] = data["co"]
            self.linear = coef[:2*dim].reshape(2, dim)
            self.quadratic = coef[2*dim:].reshape(2, -1)

    def density(self, types, i, j, delta, radius):
        keep = radius < self.radius
        i0, j0, d0, r0 = i[keep], j[keep], delta[keep], radius[keep]
        i, j = np.r_[i0, j0], np.r_[j0, i0]
        delta, r = np.r_[d0, -d0], np.r_[r0, r0]
        unit = delta / r[:, None]
        centers = np.linspace(0.90, self.radius-0.25, self.nr)
        width = 0.75 * (centers[1]-centers[0])
        diff = r[:, None] - centers
        gauss = np.exp(-0.5 * (diff/width)**2)
        sw, dsw = cutoff(r, self.radius-0.65, self.radius)
        radial = gauss * sw[:, None]
        dradial = gauss * (dsw[:, None] - diff*sw[:, None]/width**2)
        rows = 2*i + types[j]
        layers, power = [], []
        for degree in range(self.max_degree + 1):
            y, dy = tensor_components(unit, degree)
            proj = np.einsum("eqc,ec->eq", dy, unit)
            dy = (dy - proj[:, :, None]*unit[:, None, :]) / r[:, None, None]
            moment = np.zeros((2*len(types), self.nr, y.shape[1]))
            np.add.at(moment, rows, radial[:, :, None] * y[:, None, :])
            moment = moment.reshape(len(types), 2*self.nr, -1)
            gram = moment @ moment.transpose(0, 2, 1)
            power.append(gram[:, self.a, self.b])
            layers.append((moment, y, dy))
        power = np.concatenate(power, axis=1)
        return i, j, delta, unit, radial, dradial, layers, power

    def evaluate(self, species, positions, cell):
        """Return total eV, eV/Å and tensile-positive configurational stress in eV/Å³.

        Supports H/O and periodic cells with every face spacing greater than twice the cutoff.
        The archived water cells are cubic.
        """
        species = np.asarray(species)
        if not np.all(np.isin(species, ["H", "O"])):
            raise ValueError("This checkpoint supports H and O.")
        x, cell = np.asarray(positions, dtype=float), np.asarray(cell, dtype=float)
        types = (species == "O").astype(int)
        i, j = np.triu_indices(len(x), 1)
        delta = x[j] - x[i]
        inverse = np.linalg.inv(cell)
        minimum_face_spacing = 1.0 / np.max(np.linalg.norm(inverse, axis=0))
        if minimum_face_spacing <= 2*max(4.4, self.radius):
            raise ValueError("This minimum-image evaluator requires every cell face spacing to exceed twice the cutoff.")
        delta -= np.rint(delta @ inverse) @ cell
        radius = np.linalg.norm(delta, axis=1)
        keep = radius < max(4.4, self.radius)
        i, j, delta, radius = i[keep], j[keep], delta[keep], radius[keep]
        if np.any(radius < 1e-10):
            raise ValueError("Coincident distinct atoms have undefined radial force directions.")
        energy, forces, virial = pair_and_bend(types, i, j, delta, radius, self.base)

        i, j, delta, unit, radial, dradial, layers, power = self.density(types, i, j, delta, radius)
        adjoint = self.linear[types].copy()
        energy += self.bias + np.einsum("ik,ik->", power, adjoint)
        for t in (0, 1):
            own = np.flatnonzero(types == t)
            z = power[own][:, self.parents[t]]
            weights = self.quadratic[t]
            energy += np.sum((z[:, self.qa] * z[:, self.qb]) @ weights)
            symmetric = np.zeros((len(self.parents[t]), len(self.parents[t])))
            symmetric[self.qa, self.qb] = weights
            symmetric[self.qb, self.qa] += weights
            adjoint[np.ix_(own, self.parents[t])] += z @ symmetric

        grad = np.zeros_like(delta)
        channels = types[j, None]*self.nr + np.arange(self.nr)[None, :]
        for degree, (moment, y, dy) in enumerate(layers):
            lo = degree*len(self.a)
            local = adjoint[:, lo:lo+len(self.a)]
            symmetric = np.zeros((len(x), 2*self.nr, 2*self.nr))
            symmetric[:, self.a, self.b] = local
            symmetric[:, self.b, self.a] += local
            adj_moment = symmetric @ moment
            adj = adj_moment[i[:, None], channels]
            slope = np.einsum("enq,eq,en->e", adj, y, dradial, optimize=True)
            grad += slope[:, None]*unit + np.einsum("enq,eqc,en->ec", adj, dy, radial, optimize=True)
        add_edge_gradients(forces, virial, i, j, delta, grad)
        return float(energy), forces, virial / abs(np.linalg.det(cell))


def labelled_frames(path):
    """Read the water teacher extxyz schema. Model.evaluate also accepts regular NumPy arrays."""
    with Path(path).open(encoding="utf-8") as file:
        while line := file.readline():
            n = int(line)
            header = file.readline()
            props = re.search(r"Properties=(\S+)", header)[1].split(":")
            start, offsets = 0, {}
            for name, width in zip(props[::3], props[2::3]):
                offsets[name] = start
                start += int(width)
            data = [file.readline().split() for _ in range(n)]
            species = np.array([row[offsets["species"]] for row in data])
            def vector(name):
                idx = offsets[name]
                return np.array([row[idx:idx+3] for row in data], dtype=float)
            cell = np.fromstring(re.search(r'Lattice="([^"]+)', header)[1], sep=" ").reshape(3, 3)
            yield header, species, vector("pos"), cell, vector("REF_forces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz")
    parser.add_argument("--model", default=Path(__file__).with_name("water172.npz"))
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    model = WaterDictionary(args.model)
    for num, (header, species, x, cell, reference) in enumerate(labelled_frames(args.xyz)):
        if num == args.frame:
            energy, force, stress = model.evaluate(species, x, cell)
            print(json.dumps({"energy_eV": energy, "forces_eV_A": force.tolist(),
                              "stress_eV_A3": stress.tolist(),
                              "component_force_RMSE_meV_A": 1000*np.sqrt(np.mean((force-reference)**2))}))
            break
    else:
        raise ValueError("Frame index outside this file.")
