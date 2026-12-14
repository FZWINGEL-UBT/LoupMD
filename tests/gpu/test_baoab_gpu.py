"""Langevin BAOAB NPT on the GPU (plan task S4-T08): ASE 3.27's ``LangevinBAOAB`` with a barostat (Leimkuhler
and Matthews' BAOAB for the atoms, Quigley and Probert's Langevin-Hoover barostat for the cell) in the
variable-cell step. At a target of 0 K nothing is drawn, so the step is compared with ASE's own class exactly;
with a temperature the engine draws its own noise, and temperature and pressure are checked against their
targets."""
from __future__ import annotations

import numpy as np
import pytest
from ase import units
from gpu_support import maxwell_velocities, srtio3

import loupmd
from loupmd import BackendError, LoupEngine, _core

GPA = 160.21766208          # eV/A^3 in GPa


def _strained(rep=3, strain=0.99, seed=5, temp=300.0):
    at = srtio3(rep)
    at.positions += np.random.default_rng(seed).normal(scale=0.03, size=at.positions.shape)
    at.set_cell(at.cell.array * strain, scale_atoms=True)
    at.set_velocities(maxwell_velocities(at, temp, seed + 1))
    return at


def _start(eng, at):
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    eng.set_state(at.positions, at.get_velocities(), at.cell.array)


def _baoab(temp_k=300.0, t_tau_fs=50.0, p_tau_fs=500.0, pressure_gpa=0.0, full=False, **fields):
    return _core.integrator(_core.LOUP_BAOAB_NPT, 1.0, temp_k=temp_k, friction_per_fs=1.0 / t_tau_fs,
                            tau_p_fs=p_tau_fs, pressure_gpa=pressure_gpa,
                            cell_mode=_core.LOUP_CELL_FULL if full else _core.LOUP_CELL_HYDROSTATIC, **fields)


def _lammps_press_langevin_zero_noise(at, model_path, steps, t_tau_fs=50.0, p_tau_fs=500.0, full=False):
    """Reference LAMMPS fix nve + fix langevin + fix press/langevin at T = 0 K (deterministic)."""
    ref = at.copy()
    ref.calc = loupmd.calc(model_path, trusted=True)
    N = len(ref)
    dt = 1.0 * units.fs
    gamma = (1.0 / t_tau_fs) / units.fs
    dt_ps = 1e-3
    p_period_ps = p_tau_fs * 1e-3
    p_fric = p_period_ps
    p_mass = (N + 1) * units.kB * 300.0 * p_period_ps ** 2
    gjfa = (1.0 - 0.5 * p_fric * dt_ps) / (1.0 + 0.5 * p_fric * dt_ps)
    gjfb = 1.0 / (1.0 + 0.5 * p_fric * dt_ps)
    nktv2p = GPA * 1e4

    masses = ref.get_masses()[:, None]
    pos, vel, cell = ref.positions.copy(), ref.get_velocities().copy(), ref.cell.array.copy()
    frc = ref.get_forces()
    f_lang = -masses * gamma * vel  # FixLangevin::setup() at T = 0
    p_deriv = np.zeros(6)
    f_piston = np.zeros(6)
    nc = 6 if full else 3
    for _ in range(steps):
        vel += 0.5 * dt * (frc + f_lang) / masses
        pos += dt * vel
        disp = np.zeros(6)
        for i in range(nc):
            disp[i] = dt_ps * p_deriv[i] * gjfb + 0.5 * dt_ps ** 2 * f_piston[i] * gjfb / p_mass
        h_new = cell.copy()
        if not full:
            for a in range(3):
                L = np.linalg.norm(cell[a])
                h_new[a] = cell[a] * ((L + disp[a]) / L)
        else:
            h_new[0, 0] *= (cell[0, 0] + disp[0]) / cell[0, 0]
            h_new[1, 1] *= (cell[1, 1] + disp[1]) / cell[1, 1]
            h_new[2, 2] *= (cell[2, 2] + disp[2]) / cell[2, 2]
            h_new[2, 1] += disp[3]
            h_new[2, 0] += disp[4]
            h_new[1, 0] += disp[5]
        move = np.linalg.inv(cell) @ h_new
        pos = pos @ move
        cell = h_new
        ref.set_cell(cell, scale_atoms=False)
        ref.set_positions(pos)
        frc = ref.get_forces()
        stress = ref.get_stress(voigt=False, include_ideal_gas=False)
        f_lang = -masses * gamma * vel
        vel += 0.5 * dt * (frc + f_lang) / masses
        p_cur = np.zeros(6)
        if not full:
            p_vir = -float(np.trace(stress)) / 3.0 * nktv2p
            p_cur[:3] = p_vir
        else:
            p_cur[0] = -stress[0, 0] * nktv2p
            p_cur[1] = -stress[1, 1] * nktv2p
            p_cur[2] = -stress[2, 2] * nktv2p
            p_cur[3] = -stress[1, 2] * nktv2p
            p_cur[4] = -stress[0, 2] * nktv2p
            p_cur[5] = -stress[0, 1] * nktv2p
        for i in range(nc):
            f_old = f_piston[i]
            f_piston[i] = p_cur[i]
            p_deriv[i] = gjfa * p_deriv[i] + 0.5 * dt_ps * (gjfa * f_old + f_piston[i]) / p_mass
    ref.set_velocities(vel)
    return ref


@pytest.mark.parametrize("full", [False, True], ids=["hydrostatic", "full-cell"])
def test_a_run_without_noise_is_lammps_press_langevin(sto_bundle, model_path, full):
    """At T = 0 K both Langevin thermostat and GJF barostat have zero noise and match LAMMPS deterministically."""
    at, steps = _strained(), 100
    eng = LoupEngine(sto_bundle)
    _start(eng, at)
    eng.run(steps, _baoab(temp_k=0.0, full=full, thermo_every=50))
    rows = eng.read_thermo()
    cell = eng.get_cell()
    positions, velocities, _, _ = eng.get_state()

    ref = _lammps_press_langevin_zero_noise(at, model_path, steps, full=full)
    rel = np.abs(cell - ref.cell.array) / np.abs(ref.cell.array).max()
    worst = np.abs(positions - ref.positions).max()
    print(f"Langevin NPT (press/langevin) without noise, {'full cell' if full else 'hydrostatic'}, {steps} steps: "
          f"volume {at.get_volume():.2f} -> {abs(np.linalg.det(cell)):.3f} A^3; against LAMMPS: cell within "
          f"{rel.max():.1e} of its length, positions within {worst:.1e} A, velocities within "
          f"{np.abs(velocities - ref.get_velocities()).max():.1e}; temperature {rows['temp_k'][0]:.0f} K at step 50, "
          f"{rows['temp_k'][-1]:.0f} K at step 100")
    assert rel.max() < 1e-7 and worst < 1e-5
    assert abs(np.linalg.det(cell)) > at.get_volume() * 1.0005
    assert rows["temp_k"][-1] < 150.0
    assert np.allclose(rows["volume_a3"][-1], abs(np.linalg.det(cell)), rtol=1e-12)
    if not full:
        assert np.allclose(cell, cell[0, 0] * np.eye(3), rtol=0, atol=1e-9 * cell[0, 0])


@pytest.mark.full
def test_temperature_and_pressure_are_the_targets(sto_bundle):
    """The plan's criterion for the ensemble: over 20,000 steps on SrTiO3 5x5x5 the mean pressure is within its
    standard error of the target (three of them here), and so is the mean temperature."""
    at = _strained(rep=5, strain=1.0)
    eng = LoupEngine(sto_bundle)
    _start(eng, at)
    target_gpa = 1.0
    it = _baoab(temp_k=300.0, t_tau_fs=50.0, p_tau_fs=500.0, pressure_gpa=target_gpa, thermo_every=10, seed=11)
    eng.run(5_000, it)                                               # to the target volume and temperature
    eng.read_thermo()
    rows = []
    for _ in range(4):
        eng.run(5_000, it)
        rows.append(eng.read_thermo())
    rows = np.concatenate(rows)

    def mean_and_error(values, block=100):                           # blocks of 1,000 steps
        means = values[:len(values) // block * block].reshape(-1, block).mean(axis=1)
        return means.mean(), means.std(ddof=1) / np.sqrt(len(means))

    pressure, pressure_error = mean_and_error(rows["pressure_gpa"])
    temperature, temperature_error = mean_and_error(rows["temp_k"])
    volume = rows["volume_a3"]
    print(f"BAOAB NPT, SrTiO3 5x5x5, 300 K and {target_gpa:g} GPa, 20,000 steps after 5,000: pressure "
          f"{pressure:.3f} +- {pressure_error:.3f} GPa, temperature {temperature:.1f} +- {temperature_error:.1f} K, "
          f"volume {volume.mean() / len(at):.4f} A^3/atom (relative scatter {volume.std() / volume.mean():.1e})")
    assert abs(pressure - target_gpa) < 3.0 * pressure_error + 0.02
    assert abs(temperature - 300.0) < 3.0 * temperature_error + 1.0
    assert 1e-5 < volume.std() / volume.mean() < 2e-2                 # the cell moves, and stays


def test_calls_continue_and_the_state_block_carries_the_barostat(sto_bundle):
    at = _strained()
    whole = LoupEngine(sto_bundle)
    _start(whole, at)
    whole.run(200, _baoab(temp_k=0.0))

    parts = LoupEngine(sto_bundle)
    _start(parts, at)
    parts.run(100, _baoab(temp_k=0.0))
    blob = parts.export_state()
    parts.run(100, _baoab(temp_k=0.0))

    resumed = LoupEngine(sto_bundle)
    resumed.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    resumed.import_state(blob)
    resumed.run(100, _baoab(temp_k=0.0))

    reference = abs(np.linalg.det(whole.get_cell()))
    relative = [abs(abs(np.linalg.det(e.get_cell())) / reference - 1.0) for e in (parts, resumed)]
    print(f"BAOAB NPT, 200 steps in one call against two calls and against a state block imported into another "
          f"engine after 100: volume relative {relative[0]:.1e} and {relative[1]:.1e}")
    assert relative[0] < 1e-7 and relative[1] < 1e-5
    assert np.abs(resumed.get_state()[0] - whole.get_state()[0]).max() < 1e-4


def test_refusals(sto_bundle):
    eng = LoupEngine(sto_bundle)
    at = _strained()
    _start(eng, at)
    for fields, reason in (
            (dict(t_tau_fs=float("inf")), "friction_per_fs must be finite and positive for LOUP_BAOAB_NPT"),
            (dict(p_tau_fs=-1.0), "tau_p_fs must be finite and not negative"),
            (dict(pressure_gpa=float("nan")), "pressure_gpa must be finite"),
            (dict(temp_k=-1.0), "temp_k must be finite and not negative")):
        with pytest.raises(BackendError, match="loup_run: " + reason):
            eng.run(10, _baoab(**fields))
    fixed = np.zeros(len(at), dtype=bool)
    fixed[::5] = True
    eng.set_fixed_atoms(fixed)
    with pytest.raises(BackendError, match="loup_run: a barostat with fixed atoms"):
        eng.run(10, _baoab())


def test_baoab_nvt_matches_lammps_fix_baoab(sto_bundle, model_path):
    """LOUP_BAOAB (LAMMPS EXTRA-FIX/fix_baoab.cpp): deterministic T=0 K parity, fix_com, and 300 K thermalization."""
    at, steps = _strained(strain=1.0), 100
    eng = LoupEngine(sto_bundle)
    _start(eng, at)
    it0 = _core.integrator(_core.LOUP_BAOAB, 1.0, temp_k=0.0, friction_per_fs=0.02, seed=7, thermo_every=steps)
    eng.run(steps, it0)
    pos, vel, _, _ = eng.get_state()
    row = eng.read_thermo()[-1]

    ref = at.copy()
    ref.calc = loupmd.calc(model_path, trusted=True)
    dt = 1.0 * units.fs
    gamma = 0.02 / units.fs
    c1 = np.exp(-gamma * dt)
    masses = ref.get_masses()[:, None]
    rp, rv = ref.positions.copy(), ref.get_velocities().copy()
    rf = ref.get_forces()
    de_total = 0.0
    for _ in range(steps):
        rv += 0.5 * dt * rf / masses
        rp += 0.5 * dt * rv
        ke_b = 0.5 * float(np.sum(masses * rv ** 2))
        rv *= c1
        ke_a = 0.5 * float(np.sum(masses * rv ** 2))
        de_total += ke_a - ke_b
        rp += 0.5 * dt * rv
        ref.set_positions(rp)
        rf = ref.get_forces()
        rv += 0.5 * dt * rf / masses
    assert np.abs(pos - rp).max() < 1e-5
    assert np.abs(vel - rv).max() < 1e-5
    assert float(row["conserved"]) == pytest.approx(
        float(row["e_pot"]) + float(row["e_kin"]) - de_total, abs=1e-4)

    # Thermalization at 300 K with fix_com=1 keeps COM momentum zero
    _start(eng, at)
    it300 = _core.integrator(_core.LOUP_BAOAB, 1.0, temp_k=300.0, friction_per_fs=0.02, seed=11,
                             fix_com=1, thermo_every=50)
    eng.run(2000, it300)
    rows = eng.read_thermo()
    _, vel_c, _, _ = eng.get_state()
    com_p = np.abs((at.get_masses()[:, None] * vel_c).sum(axis=0)).max()
    assert com_p < 1e-6
    assert 260.0 < rows["temp_k"][10:].mean() < 340.0
    eng.set_fixed_atoms(None)
    assert eng.run(10, _baoab(p_tau_fs=0.0)).final_temperature_k > 100.0      # 0: ASE's default, 20 T_tau


def test_lm_md_runs_npt_and_resumes(model_path, tmp_path):
    """``lm.md(ensemble="NPT")`` is Langevin BAOAB: rows with volume and pressure, a resumed run that goes on with
    the barostat's momentum from the restart, and the ASE drop-in."""
    from loupmd import output
    from loupmd.ase import md as ase_md

    at = _strained()
    ff = loupmd.load(model_path, trusted=True)
    result = loupmd.md(at, model=ff, ensemble="NPT", temperature_K=300.0, pressure_GPa=1.0, timestep_fs=1.0,
                       steps=400, seed=4, output=loupmd.Output(str(tmp_path / "npt"), thermo_every=20,
                                                               trajectory_every=200, restart_every=200))
    sim = result.simulation
    volume_400 = sim.atoms.get_volume()
    sim.close()
    again = loupmd.Simulation.resume(tmp_path / "npt", force_field=ff)
    again.run(steps=200)
    final = again.atoms.get_volume()
    again.close()
    header, rows = output.read_thermo(tmp_path / "npt")
    volumes = np.array([float(row[8]) for row in rows]) * len(at)
    pressures = np.array([float(row[9]) for row in rows])
    temperatures = np.array([float(row[4]) for row in rows])

    atoms = at.copy()
    dyn = ase_md.LangevinBAOAB(atoms, 1.0 * units.fs, temperature_K=300.0, externalstress=-1.0 / GPA,
                               hydrostatic=True, T_tau=50.0 * units.fs, model=ff, seed=4)
    dyn.run(200)
    print(f"lm.md(ensemble='NPT') at 300 K and 1 GPa from the compressed SrTiO3 3x3x3: volume {volumes[0]:.2f} -> "
          f"{volume_400:.2f} A^3 after 400 steps, {final:.2f} after 200 more from the restart; pressure "
          f"{pressures[0]:.2f} GPa at step 0, mean of steps 300 to 600 {pressures[15:].mean():.2f} GPa; temperature "
          f"mean of steps 300 to 600 {temperatures[15:].mean():.0f} K; the drop-in after 200 steps: "
          f"{atoms.get_volume():.2f} A^3")
    assert "NPT, Langevin thermostat and Langevin barostat (experimental)" in result.summary
    assert header == list(output.THERMO_HEADER + output.NPT_COLUMNS)
    assert [int(row[0]) for row in rows] == list(range(0, 601, 20))
    assert volumes[20] == pytest.approx(volume_400, rel=1e-12) and volumes[-1] == pytest.approx(final, rel=1e-12)
    assert volume_400 > at.get_volume() * 1.02 and atoms.get_volume() > at.get_volume() * 1.01
    assert pressures[0] > 5.0 and abs(pressures[15:].mean() - 1.0) < 1.5
    assert 240.0 < temperatures[15:].mean() < 360.0


def _lammps_baoab_press_zero_noise(at, model_path, steps, friction_per_fs=0.02, p_tau_fs=500.0, full=False):
    """Reference LAMMPS fix baoab + fix press/langevin at T = 0 K (deterministic): B A O A, the piston's move of the
    cell and the atoms, the force, B, then the piston's update from the virial pressure."""
    ref = at.copy()
    ref.calc = loupmd.calc(model_path, trusted=True)
    N = len(ref)
    dt = 1.0 * units.fs
    c1 = np.exp(-(friction_per_fs / units.fs) * dt)
    dt_ps = 1e-3
    p_period_ps = p_tau_fs * 1e-3
    p_fric = p_period_ps
    p_mass = (N + 1) * units.kB * 300.0 * p_period_ps ** 2
    gjfa = (1.0 - 0.5 * p_fric * dt_ps) / (1.0 + 0.5 * p_fric * dt_ps)
    gjfb = 1.0 / (1.0 + 0.5 * p_fric * dt_ps)
    nktv2p = GPA * 1e4

    masses = ref.get_masses()[:, None]
    pos, vel, cell = ref.positions.copy(), ref.get_velocities().copy(), ref.cell.array.copy()
    frc = ref.get_forces()
    p_deriv = np.zeros(6)
    f_piston = np.zeros(6)
    nc = 6 if full else 3
    for _ in range(steps):
        vel += 0.5 * dt * frc / masses
        pos += 0.5 * dt * vel
        vel *= c1
        pos += 0.5 * dt * vel
        disp = np.zeros(6)
        for i in range(nc):
            disp[i] = dt_ps * p_deriv[i] * gjfb + 0.5 * dt_ps ** 2 * f_piston[i] * gjfb / p_mass
        h_new = cell.copy()
        if not full:
            for a in range(3):
                L = np.linalg.norm(cell[a])
                h_new[a] = cell[a] * ((L + disp[a]) / L)
        else:
            h_new[0, 0] *= (cell[0, 0] + disp[0]) / cell[0, 0]
            h_new[1, 1] *= (cell[1, 1] + disp[1]) / cell[1, 1]
            h_new[2, 2] *= (cell[2, 2] + disp[2]) / cell[2, 2]
            h_new[2, 1] += disp[3]
            h_new[2, 0] += disp[4]
            h_new[1, 0] += disp[5]
        pos = pos @ (np.linalg.inv(cell) @ h_new)
        cell = h_new
        ref.set_cell(cell, scale_atoms=False)
        ref.set_positions(pos)
        frc = ref.get_forces()
        stress = ref.get_stress(voigt=False, include_ideal_gas=False)
        vel += 0.5 * dt * frc / masses
        p_cur = np.zeros(6)
        if not full:
            p_cur[:3] = -float(np.trace(stress)) / 3.0 * nktv2p
        else:
            p_cur[:] = [-stress[0, 0], -stress[1, 1], -stress[2, 2], -stress[1, 2], -stress[0, 2], -stress[0, 1]]
            p_cur *= nktv2p
        for i in range(nc):
            f_old = f_piston[i]
            f_piston[i] = p_cur[i]
            p_deriv[i] = gjfa * p_deriv[i] + 0.5 * dt_ps * (gjfa * f_old + f_piston[i]) / p_mass
    ref.set_velocities(vel)
    return ref


@pytest.mark.parametrize("full", [False, True], ids=["hydrostatic", "full-cell"])
def test_baoab_npt_without_noise_is_lammps_fix_baoab_and_press_langevin(sto_bundle, model_path, full):
    """LOUP_BAOAB_PRESS_NPT (lm.integrators.BAOAB with a pressure) at 0 K against fix baoab + fix press/langevin."""
    at, steps = _strained(), 100
    eng = LoupEngine(sto_bundle)
    _start(eng, at)
    it = _core.integrator(_core.LOUP_BAOAB_PRESS_NPT, 1.0, temp_k=0.0, friction_per_fs=0.02, tau_p_fs=500.0,
                          pressure_gpa=0.0, cell_mode=_core.LOUP_CELL_FULL if full else _core.LOUP_CELL_HYDROSTATIC,
                          thermo_every=50)
    eng.run(steps, it)
    cell = eng.get_cell()
    positions, velocities, _, _ = eng.get_state()
    ref = _lammps_baoab_press_zero_noise(at, model_path, steps, full=full)
    rel = np.abs(cell - ref.cell.array) / np.abs(ref.cell.array).max()
    worst = np.abs(positions - ref.positions).max()
    print(f"BAOAB NPT without noise, {'full cell' if full else 'hydrostatic'}, {steps} steps: volume "
          f"{at.get_volume():.2f} -> {abs(np.linalg.det(cell)):.3f} A^3; against LAMMPS: cell within {rel.max():.1e} "
          f"of its length, positions within {worst:.1e} A, velocities within "
          f"{np.abs(velocities - ref.get_velocities()).max():.1e}")
    assert rel.max() < 1e-7 and worst < 1e-5
    assert np.abs(velocities - ref.get_velocities()).max() < 1e-5
    assert abs(np.linalg.det(cell)) > at.get_volume() * 1.0005


def test_lm_baoab_npt_heats_and_expands_and_holds_the_centre_of_mass(model_path):
    """lm.integrators.BAOAB with a pressure through lm.Simulation: a compressed SrTiO3 3x3x3 at 300 K and 0 GPa
    expands, its temperature reaches the target, the total momentum stays zero (fixcm), and the report names it."""
    at = _strained()
    ff = loupmd.load(model_path, trusted=True)
    record = loupmd.integrators.BAOAB(timestep_fs=1.0, temperature_K=300.0, friction_per_fs=0.02, pressure_GPa=0.0)
    assert record.barostat and record.to_config(seed=1).scheme == "baoab_press"
    sim = loupmd.Simulation(at, ff, integrator=record, seed=3)
    sim.run(steps=1500)
    got = sim.atoms
    sim.close()
    momentum = np.abs((got.get_masses()[:, None] * got.get_velocities()).sum(axis=0)).max()
    print(f"BAOAB NPT 1500 steps: volume {at.get_volume():.2f} -> {got.get_volume():.2f} A^3, "
          f"T {got.get_temperature():.0f} K, total momentum {momentum:.1e}")
    assert got.get_volume() > at.get_volume() * 1.005
    assert 150.0 < got.get_temperature() < 450.0
    assert momentum < 1e-6
