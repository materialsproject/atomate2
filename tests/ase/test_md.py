"""
Test ASE MD implementation.

Most of the heavy tests of the AseMDMaker class are via forcefields
Light tests here to validate that base classes work as intended
"""

import logging
import os

import numpy as np
import pytest
from jobflow import run_locally
from pymatgen.io.vasp.outputs import Xdatcar

from atomate2.ase.md import GFNxTBMDMaker, LennardJonesMDMaker
from atomate2.ase.schemas import AseStructureTaskDoc

try:
    from tblite.ase import TBLite
except ImportError:
    TBLite = None

name_to_maker = {"LJ": LennardJonesMDMaker}
if TBLite is not None:
    name_to_maker["GFN-xTB"] = GFNxTBMDMaker

_mb_velocity_seed = 2820285082114


def test_npt_init_kwargs(si_structure, clean_dir, caplog):
    """Checks correct initialization of NPT kwargs."""

    from ase.md.nose_hoover_chain import MTKNPT
    from ase.md.npt import NPT
    from ase.md.nptberendsen import NPTBerendsen
    from ase.units import bar

    for dyn in ("berendsen", NPTBerendsen):
        npt_berend_str = LennardJonesMDMaker(
            ensemble="npt",
            dynamics=dyn,
            temperature=300,
            pressure=1.0,
            n_steps=1,
            ase_md_kwargs={"compressibility_au": 4.5 * bar},
        )
        # The run_ase is necessary for correct class instantiation
        npt_berend_str.run_ase(si_structure)
        assert "pressure_au" in npt_berend_str.ase_md_kwargs
        assert "externalstress" not in npt_berend_str.ase_md_kwargs

    for dyn in ("nose-hoover-chain", MTKNPT):
        npt_mtk_str = LennardJonesMDMaker(
            ensemble="npt",
            dynamics=dyn,
            temperature=300,
            pressure=1.0,
            n_steps=1,
            ase_md_kwargs={"tdamp": 10, "pdamp": 100},
        )
        # The run_ase is necessary for correct class instantiation
        npt_mtk_str.run_ase(si_structure)
        assert "pressure_au" in npt_mtk_str.ase_md_kwargs
        assert "externalstress" not in npt_mtk_str.ase_md_kwargs

    caplog.set_level(logging.WARNING)
    for dyn in ("nose-hoover", NPT):
        npt_nh_str = LennardJonesMDMaker(
            ensemble="npt", dynamics=dyn, temperature=300, pressure=1.0, n_steps=1
        )
        npt_nh_str.run_ase(si_structure)
        assert "externalstress" in npt_nh_str.ase_md_kwargs
        assert "pressure_au" not in npt_nh_str.ase_md_kwargs
        assert "The `NPT` module in ASE is no longer recommended" in caplog.text


def test_nvt_nose_hoover_chain(si_structure, clean_dir):
    """NoseHooverChainNVT runs at a constant temperature only."""
    maker = LennardJonesMDMaker(
        ensemble="nvt",
        dynamics="nose-hoover-chain",
        temperature=300,
        n_steps=5,
        ase_md_kwargs={"tdamp": 10, "tchain": 1},
    )
    result = maker.run_ase(si_structure)
    assert len(result.trajectory) == 6

    maker = LennardJonesMDMaker(
        ensemble="nvt",
        dynamics="nose-hoover-chain",
        temperature=[300, 600],
        n_steps=5,
        ase_md_kwargs={"tdamp": 10},
    )
    with pytest.raises(ValueError, match="cannot follow a temperature schedule"):
        maker.run_ase(si_structure)


def get_positions_from_seed_and_dyn(structure, seed, dynamics, ase_md_kwargs):
    """Final positions of a 5-step NVT run at 300 K with the Lennard-Jones potential."""
    maker = LennardJonesMDMaker(
        ensemble="nvt",
        dynamics=dynamics,
        temperature=300,
        n_steps=5,
        mb_velocity_seed=seed,
        ase_md_kwargs=dict(ase_md_kwargs),
    )
    return maker.run_ase(structure).final_mol_or_struct.cart_coords


@pytest.mark.parametrize(
    ("dynamics", "ase_md_kwargs"),
    [("langevin", {}), ("andersen", {"andersen_prob": 0.5})],
)
def test_random_dynamics_seed(si_structure, clean_dir, dynamics, ase_md_kwargs):
    """mb_velocity_seed also seeds the random numbers of Langevin and Andersen."""
    si_structure.add_site_property("velocities", [[0.0, 0.0, 0.0]] * len(si_structure))
    positions = [
        get_positions_from_seed_and_dyn(si_structure, seed, dynamics, ase_md_kwargs)
        for seed in (1, 1, 2)
    ]
    assert positions[0] == pytest.approx(positions[1])
    assert positions[0] != pytest.approx(positions[2])


def test_md_seed_defaults(si_structure, clean_dir):
    """Dynamics without an rng argument run as before, and a given rng is kept."""
    maker = LennardJonesMDMaker(
        ensemble="nvt",
        dynamics="berendsen",
        temperature=[300, 600],
        n_steps=5,
        mb_velocity_seed=1,
        ase_md_kwargs={"taut": 100},
    )
    assert len(maker.run_ase(si_structure).trajectory) == 6

    si_structure.add_site_property("velocities", [[0.0, 0.0, 0.0]] * len(si_structure))
    positions = [
        get_positions_from_seed_and_dyn(
            si_structure, seed, "langevin", {"rng": np.random.default_rng(7)}
        )
        for seed in (1, 2)
    ]
    assert positions[0] == pytest.approx(positions[1])


@pytest.mark.parametrize("calculator_name", list(name_to_maker))
def test_ase_nvt_maker(calculator_name, lj_fcc_ne_pars, fcc_ne_structure, clean_dir):
    # Langevin thermostat no longer works with single atom structures in ase>3.24.x
    structure = fcc_ne_structure * (2, 2, 2)
    # reference_energies_per_atom = {
    #     "LJ": -0.0179726955438795,
    #     "GFN-xTB": -160.93692979071128,
    # }

    md_job = name_to_maker[calculator_name](
        calculator_kwargs=lj_fcc_ne_pars if calculator_name == "LJ" else {},
        mb_velocity_seed=_mb_velocity_seed,
        temperature=1000,
        ensemble="nvt",
        n_steps=100,
        tags=["test"],
        store_trajectory="partial",
    ).make(structure)

    response = run_locally(md_job)
    output = response[md_job.uuid][1].output

    assert isinstance(output, AseStructureTaskDoc)
    assert output.tags == ["test"]

    # TODO: ASE MD runs very inconsistent
    # assert output.output.energy_per_atom == pytest.approx(
    #     reference_energies_per_atom[calculator_name],
    #     abs=1e-3,
    # )
    assert output.structure.volume == pytest.approx(structure.volume)


@pytest.mark.parametrize("calculator_name", ["LJ"])
def test_ase_npt_maker(calculator_name, lj_fcc_ne_pars, fcc_ne_structure, tmp_dir):
    os.environ["OMP_NUM_THREADS"] = "1"

    reference_energies_per_atom = {
        "LJ": 0.01705592581943574,
    }

    structure = fcc_ne_structure.to_conventional() * (3, 3, 3)

    md_job = name_to_maker[calculator_name](
        calculator_kwargs=lj_fcc_ne_pars if calculator_name == "LJ" else {},
        mb_velocity_seed=_mb_velocity_seed,
        temperature=1000,
        ensemble="npt",
        n_steps=(n_steps := 100),
        pressure=[0, 10],
        dynamics="nose-hoover",
        traj_file="XDATCAR",
        traj_file_fmt="xdatcar",
        store_trajectory="partial",
        ionic_step_data=("energy", "stress"),
    ).make(structure)

    response = run_locally(md_job)
    output = response[md_job.uuid][1].output

    assert isinstance(output, AseStructureTaskDoc)
    assert output.output.energy_per_atom == pytest.approx(
        reference_energies_per_atom[calculator_name]
    )

    assert os.path.isfile("XDATCAR")
    xdatcar = Xdatcar("XDATCAR")
    assert len(xdatcar.structures) == len(output.objects["trajectory"])
    assert len(xdatcar.structures) == len(output.output.ionic_steps)

    assert len(output.objects["trajectory"]) == n_steps + 1


def _with_velocities(structure, temperature: float, seed: int = 0):
    """Structure with Maxwell-Boltzmann velocities (pymatgen convention, A/fs),
    without center-of-mass motion."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = structure.to_ase_atoms()
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=temperature, rng=np.random.default_rng(seed)
    )
    Stationary(atoms)
    return AseAtomsAdaptor.get_structure(atoms), atoms.get_temperature()


@pytest.mark.parametrize("ensemble", ["nve", "nvt"])
@pytest.mark.parametrize("site_property", ["velocities", "momenta"])
def test_md_continues_from_input_velocities(
    lj_fcc_ne_pars, fcc_ne_structure, ensemble, site_property
):
    """Velocities of the input structure (e.g. of a previous MD run) are kept.

    pymatgen stores them as "velocities" (A/fs) in recent versions and as
    "momenta" in older ones; both must be continued, and not replaced by new
    Maxwell-Boltzmann velocities at the target temperature.
    """
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.units import fs

    structure = fcc_ne_structure * (3, 3, 3)
    atoms = structure.to_ase_atoms()
    MaxwellBoltzmannDistribution(atoms, temperature_K=30, rng=np.random.default_rng(0))
    Stationary(atoms)
    motion = (
        atoms.get_momenta()
        if site_property == "momenta"
        else atoms.get_velocities() * fs
    )
    structure.add_site_property(site_property, motion.tolist())

    result = LennardJonesMDMaker(
        ensemble=ensemble, temperature=300, n_steps=1, calculator_kwargs=lj_fcc_ne_pars
    ).run_ase(structure)
    assert result.trajectory.frame_properties[0]["temperature"] == pytest.approx(
        atoms.get_temperature()
    )


def test_npt_nose_hoover_rotates_atoms_with_cell(lj_fcc_ne_pars):
    """ASE NPT needs an upper-triangular cell: the structure must not change."""
    from pymatgen.core import Lattice, Structure

    hcp = Structure(
        Lattice.hexagonal(3.16, 5.16),
        ["Ne", "Ne"],
        [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]],
    ) * (2, 2, 2)
    structure, temperature = _with_velocities(hcp, 30)
    result = LennardJonesMDMaker(
        ensemble="npt",
        dynamics="nose-hoover",
        temperature=30,
        pressure=0.0,
        n_steps=1,
        calculator_kwargs=lj_fcc_ne_pars,
    ).run_ase(structure)
    first = result.trajectory.get_structure(0)
    np.testing.assert_allclose(
        np.sort(first.distance_matrix.ravel()),
        np.sort(structure.distance_matrix.ravel()),
        atol=1e-6,
    )
    assert result.trajectory.frame_properties[0]["temperature"] == pytest.approx(
        temperature
    )


@pytest.mark.parametrize("site_property", ["velocities", "momenta"])
def test_md_reset_velocities(lj_fcc_ne_pars, fcc_ne_structure, site_property):
    """With reset_velocities, input velocities are ignored."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.units import fs

    plain = fcc_ne_structure * (3, 3, 3)
    atoms = plain.to_ase_atoms()
    MaxwellBoltzmannDistribution(atoms, temperature_K=30, rng=np.random.default_rng(0))
    motion = (
        atoms.get_momenta()
        if site_property == "momenta"
        else atoms.get_velocities() * fs
    )
    moving = plain.copy()
    moving.add_site_property(site_property, motion.tolist())

    def first_frame(structure, ensemble):
        result = LennardJonesMDMaker(
            ensemble=ensemble,
            temperature=300,
            n_steps=1,
            mb_velocity_seed=3,
            reset_velocities=True,
            calculator_kwargs=lj_fcc_ne_pars,
        ).run_ase(structure)
        return result.trajectory.frame_properties[0]

    # NVT: the same Maxwell-Boltzmann velocities as from a structure without any
    np.testing.assert_allclose(
        first_frame(moving, "nvt")["velocities"],
        first_frame(plain, "nvt")["velocities"],
    )
    assert first_frame(moving, "nvt")["temperature"] == pytest.approx(300, rel=0.5)
    # NVE: starts at rest, as from a structure without velocities
    assert first_frame(moving, "nve")["temperature"] == pytest.approx(0)
