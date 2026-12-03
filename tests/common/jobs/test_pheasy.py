"""Tests for the anharmonic force constant fit of the pheasy workflow.

Forces come from ASE's EMT potential, so the jobs run end to end without any
DFT reference data.
"""

import math
import subprocess
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from jobflow import run_locally
from phonopy.file_IO import parse_FORCE_CONSTANTS, write_FORCE_CONSTANTS
from phonopy.harmonic.force_constants import full_fc_to_compact_fc
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

import atomate2.common.jobs.pheasy as pheasy_jobs
from atomate2.common.jobs.pheasy import (
    _check_lasso_alpha,
    _fit_harmonic_force_constants,
    _force_fit_errors,
    _get_num_anharmonic_supercells,
    _get_num_free_fcs,
    _run_harmonic_fit,
    generate_frequencies_eigenvectors,
    generate_phonon_displacements,
)
from atomate2.common.jobs.phonons import _generate_phonon_object

# fcs_cutoff_radius in Bohr. 8 Bohr (4.2 A) covers the first two neighbour
# shells of fcc Cu (2.55 and 3.61 A) and stays inside the 10.8 A supercell.
FCS_CUTOFF_RADIUS = [-1, 8, 8]

COMMON_KWARGS = {
    "supercell_matrix": [[3, 0, 0], [0, 3, 0], [0, 0, 3]],
    "displacement": 0.01,
    "sym_reduce": True,
    "symprec": 1e-3,
    "use_symmetrized_structure": None,
    "kpath_scheme": "seekpath",
    "code": "vasp",
}

FIT_KWARGS = {
    "total_dft_energy": None,
    "static_run_job_dir": None,
    "static_run_uuid": None,
    "born_run_job_dir": None,
    "born_run_uuid": None,
    "optimization_run_job_dir": None,
    "optimization_run_uuid": None,
}


def _emt_displacement_data(structures: list[Structure]) -> dict:
    forces = []
    for structure in structures:
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = EMT()
        forces.append(atoms.get_forces().tolist())
    return {
        "forces": forces,
        "displaced_structures": structures,
        "dirs": [None] * len(structures),
        "uuids": [None] * len(structures),
    }


def _max_abs_fc(filename: Path, key: str) -> float:
    with h5py.File(filename) as f:
        return float(np.abs(f[key][:]).max())


def _cu_structure() -> Structure:
    return AseAtomsAdaptor.get_structure(bulk("Cu", "fcc", a=3.61, cubic=True))


@pytest.mark.parametrize("num_displaced_supercells", [0, 3])
def test_harmonic_and_anharmonic_split(tmp_dir, num_displaced_supercells):
    """The fit job must split the forces where the displacement job did.

    Before this was fixed, the fit job used one harmonic supercell fewer than
    the displacement job made, and it ignored num_displaced_supercells.
    """
    # a distorted Cu cell needs more than three finite displacements, so the
    # random-displacement path is used for the harmonic force constants
    structure = Structure(
        Lattice.orthorhombic(3.6, 3.7, 3.8),
        ["Cu"] * 4,
        [[0, 0, 0], [0.5, 0.5, 0.02], [0.5, 0.03, 0.5], [0.01, 0.5, 0.5]],
    )
    kwargs = {**COMMON_KWARGS, "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}
    assert len(_generate_phonon_object(structure, **kwargs).displacements) > 3
    anhar_kwargs = {
        "cal_anhar_fcs": True,
        "fcs_cutoff_radius": [-1, 6, 6],
        "num_displaced_supercells": num_displaced_supercells,
    }

    job = generate_phonon_displacements(
        structure=structure,
        displacement_anhar=0.03,
        num_disp_anhar=20,
        **anhar_kwargs,
        **kwargs,
    )
    responses = run_locally(job, create_folders=True, ensure_success=True)
    displacements = responses[job.uuid][1].output
    # the harmonic set, 20 anharmonic supercells, then the undisplaced supercell
    num_har = len(displacements) - 20 - 1
    assert num_har == (num_displaced_supercells or 14)

    job = generate_frequencies_eigenvectors(
        structure=structure,
        displacement_data=_emt_displacement_data(displacements),
        **anhar_kwargs,
        **FIT_KWARGS,
        **kwargs,
    )
    with pytest.warns(UserWarning, match="harmonic LASSO fit now runs with --tol 1e-8"):
        run_locally(job, create_folders=True, ensure_success=True)

    (fit_dir,) = (path.parent for path in Path.cwd().glob("job_*/disp_matrix.npy"))
    harmonic = np.load(fit_dir / "disp_matrix.npy")
    anharmonic = np.load(fit_dir / "disp_matrix_anhar.npy")
    assert harmonic.shape[0] == num_har
    assert anharmonic.shape[0] == 20

    # the anharmonic set is drawn with its own seed, so its directions differ
    # from those of the random harmonic set
    assert not np.allclose(harmonic[0] / 0.01, anharmonic[0] / 0.03)


def test_atom_on_cell_face(tmp_dir):
    """An atom on a cell face must not spoil the harmonic fit.

    pheasy used to build its own supercell from POSCAR. Reading POSCAR can move
    an atom on a cell face by one lattice vector, and the atoms of that supercell
    then no longer matched the order of the force data.
    """
    # Cu on the diamond sites of an fcc primitive cell, with the second atom
    # just below x = 1 instead of at x = 0, as in a relaxed Si cell. For this
    # lattice, reading POSCAR moves that atom by one lattice vector.
    structure = Structure(
        Lattice([[0, 2.725, 2.725], [2.725, 0, 2.725], [2.725, 2.725, 0]]),
        ["Cu", "Cu"],
        [[0.25, 0.25, 0.25], [1 - 1e-16, 0, 0]],
    )
    kwargs = {
        **COMMON_KWARGS,
        "supercell_matrix": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        "cal_anhar_fcs": False,
        "fcs_cutoff_radius": FCS_CUTOFF_RADIUS,
    }

    job = generate_phonon_displacements(
        structure=structure,
        num_displaced_supercells=0,
        displacement_anhar=0.03,
        num_disp_anhar=0,
        **kwargs,
    )
    responses = run_locally(job, create_folders=True, ensure_success=True)
    job = generate_frequencies_eigenvectors(
        structure=structure,
        displacement_data=_emt_displacement_data(responses[job.uuid][1].output),
        **FIT_KWARGS,
        **kwargs,
    )
    run_locally(job, create_folders=True, ensure_success=True)

    (fit_dir,) = (path.parent for path in Path.cwd().glob("job_*/disp_matrix.npy"))
    fc = parse_FORCE_CONSTANTS(str(fit_dir / "FORCE_CONSTANTS"))
    disps = np.load(fit_dir / "disp_matrix.npy")
    forces = np.load(fit_dir / "force_matrix.npy")
    residual = forces + np.einsum("ijab,njb->nia", fc, disps)
    assert np.linalg.norm(residual) < 0.05 * np.linalg.norm(forces)


def test_get_num_anharmonic_supercells(monkeypatch):
    phonon = _generate_phonon_object(_cu_structure(), **COMMON_KWARGS)
    kwargs = {
        "supercell": phonon.supercell,
        "symprec": COMMON_KWARGS["symprec"],
        "anhar_max_order": 3,
        "fcs_cutoff_radius": [-1, 12, 10],
        "anhar_fit_methods": ["one-shot"],
    }

    # a value set by the user is used as it is
    assert _get_num_anharmonic_supercells(num_disp_anhar=7, **kwargs) == 7

    # sized from the free force constants, above the floor of 20
    assert _get_num_free_fcs(
        phonon.supercell, COMMON_KWARGS["symprec"], 3, [-1, 12]
    ) == (25, 349)
    assert _get_num_anharmonic_supercells(num_disp_anhar=0, **kwargs) == 108

    # the first cutoff is not used, since pheasy fits fc2 without a cutoff
    fc2_cutoff = {**kwargs, "fcs_cutoff_radius": [5, 12, 10]}
    assert _get_num_anharmonic_supercells(num_disp_anhar=0, **fc2_cutoff) == 108

    # fourth order, with the three-body limit this workflow passes to pheasy
    order_4 = {**kwargs, "anhar_max_order": 4, "anhar_fit_methods": ["cocktail"]}
    assert _get_num_anharmonic_supercells(num_disp_anhar=0, **order_4) == 224

    # a binary compound, L1_2 Cu3Au
    cu3au = Structure(
        Lattice.cubic(3.75),
        ["Au", "Cu", "Cu", "Cu"],
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    binary = {
        **kwargs,
        "supercell": _generate_phonon_object(cu3au, **COMMON_KWARGS).supercell,
    }
    assert _get_num_anharmonic_supercells(num_disp_anhar=0, **binary) == 337

    # above the ceiling the job stops
    monkeypatch.setattr(pheasy_jobs, "_MAX_NUM_DISP_ANHAR", 30)
    with pytest.raises(ValueError, match="more than the limit of 30"):
        _get_num_anharmonic_supercells(num_disp_anhar=0, **kwargs)


def test_run_harmonic_fit(monkeypatch):
    """The pheasy commands of the harmonic fit."""
    calls = []

    def fake_run(args, cwd, check):
        calls.append((args, cwd, check))

    monkeypatch.setattr(pheasy_jobs.subprocess, "run", fake_run)
    matrix = np.diag([2, 3, 4])

    _run_harmonic_fit(matrix, 1e-3, 5, use_lasso=True, random_seed=103)
    assert [args[11] for args, _, _ in calls] == ["-s", "-c", "-d", "-f"]
    assert all(cwd is None and check for _, cwd, check in calls)
    assert "--rasr BHH" in " ".join(calls[1][0])
    fit = " ".join(calls[-1][0])
    assert "-l LASSO --std --tol 1e-8 --seed 103 --rasr BHH --ndata 5" in fit

    calls.clear()
    _run_harmonic_fit(matrix, 1e-3, 5, use_lasso=True, random_seed=103, rasr=None)
    assert "--rasr" not in " ".join(calls[1][0])
    assert "--rasr" not in " ".join(calls[-1][0])

    calls.clear()
    _run_harmonic_fit(matrix, 1e-3, 5, use_lasso=True, random_seed=103, dipole=True)
    assert " ".join(calls[1][0]).endswith("-c --rasr BHH --nac 3")
    assert "--rasr BHH --nac 3 --ndata 5" in " ".join(calls[-1][0])

    calls.clear()
    _run_harmonic_fit(
        matrix, 1e-3, 5, use_lasso=True, random_seed=103, rasr=None, dipole=True
    )
    assert "--nac" not in " ".join(calls[1][0])
    assert "--nac" not in " ".join(calls[-1][0])

    calls.clear()
    work_dir = Path("fit_dir")
    _run_harmonic_fit(
        matrix, 1e-3, 3, use_lasso=False, random_seed=103, work_dir=work_dir
    )
    assert all(cwd == work_dir for _, cwd, _ in calls)
    fit = " ".join(calls[-1][0])
    assert "-f --full_ifc --rasr BHH --ndata 3" in fit
    assert "LASSO" not in fit

    calls.clear()
    monkeypatch.setattr(pheasy_jobs.SETTINGS, "PHEASY_CMD", "srun -n 1 pheasy")
    _run_harmonic_fit(matrix, 1e-3, 5, use_lasso=True, random_seed=103)
    assert all(args[:4] == ["srun", "-n", "1", "pheasy"] for args, _, _ in calls)


@pytest.mark.parametrize(
    ("metrics", "expected_label", "expected_calls"),
    [
        (
            {None: (0.01, 0.002), "BHH": (0.012, 0.003), "BH": (0.011, 0.002)},
            "BHH",
            [None, "BHH"],
        ),
        (
            {None: (0.01, 0.002), "BHH": (0.02, 0.004), "BH": (0.012, 0.003)},
            "BH",
            [None, "BHH", "BH"],
        ),
        (
            {None: (0.01, 0.002), "BHH": "error", "BH": (0.012, 0.003)},
            "BH",
            [None, "BHH", "BH"],
        ),
        (
            {None: (0.01, 0.002), "BHH": (0.012, 0.02), "BH": (0.02, 0.004)},
            "ASR",
            [None, "BHH", "BH"],
        ),
        (
            {None: (0.0, 0.0), "BHH": (1e-6, 1e-7), "BH": (1e-6, 1e-7)},
            "BHH",
            [None, "BHH"],
        ),
        (
            {None: (0.05, 0.02), "BHH": (0.05, 0.02), "BH": (0.05, 0.02)},
            "BHH",
            [None, "BHH"],
        ),
    ],
)
def test_fit_harmonic_force_constants_fallback(
    tmp_dir, monkeypatch, metrics, expected_label, expected_calls
):
    """Select BHH, BH, or ASR based on relative error ratio and force RMSE."""
    for name in ("POSCAR", "SPOSCAR", "disp_matrix.npy", "force_matrix.npy"):
        Path(name).write_text("stub")

    seen = []

    def fake_fit(*_args, work_dir, rasr, **_kwargs):
        seen.append(rasr)
        if metrics[rasr] == "error":
            raise subprocess.CalledProcessError(1, ["pheasy"])
        (work_dir / "FORCE_CONSTANTS").write_text(f"fc_{rasr or 'ASR'}")

    def fake_errors(fc_file, *_args):
        tag = fc_file.read_text().removeprefix("fc_")
        return metrics[None if tag == "ASR" else tag]

    monkeypatch.setattr(pheasy_jobs, "_run_harmonic_fit", fake_fit)
    monkeypatch.setattr(pheasy_jobs, "_force_fit_errors", fake_errors)

    kept = _fit_harmonic_force_constants(
        phonon=None,
        supercell_matrix=np.eye(3, dtype=int),
        symprec=1e-3,
        num_har=5,
        use_lasso=True,
        random_seed=103,
        disps=np.zeros((1, 1, 3)),
        forces=np.zeros((1, 1, 3)),
    )

    assert kept == expected_label
    assert seen == expected_calls
    assert Path("FORCE_CONSTANTS").read_text() == f"fc_{expected_label}"


@pytest.mark.parametrize(
    ("born", "expected_calls", "expected_label"),
    [
        (
            True,
            [(None, False), ("BHH", True), ("BHH", False), ("BH", True)],
            "BH with dipole",
        ),
        (False, [(None, False), ("BHH", False), ("BH", False)], "BH"),
    ],
)
def test_fit_harmonic_force_constants_dipole_order(
    tmp_dir, monkeypatch, born, expected_calls, expected_label
):
    """With dipole, BHH and BH are each tried first with the dipole-dipole term.

    Without born.fmt, the fits with the dipole-dipole term are skipped.
    """
    for name in ("POSCAR", "SPOSCAR", "disp_matrix.npy", "force_matrix.npy"):
        Path(name).write_text("stub")
    if born:
        Path("born.fmt").write_text("born")

    seen = []

    def fake_fit(*_args, work_dir, rasr, dipole, **_kwargs):
        seen.append((rasr, dipole))
        assert (work_dir / "born.fmt").exists() == dipole
        (work_dir / "FORCE_CONSTANTS").write_text(f"fc_{rasr}_{dipole}")

    def fake_errors(fc_file, *_args):
        # only the BH fits are within the limits
        return (
            (0.01, 0.002)
            if fc_file.read_text() in ("fc_None_False", "fc_BH_True", "fc_BH_False")
            else (0.1, 0.02)
        )

    monkeypatch.setattr(pheasy_jobs, "_run_harmonic_fit", fake_fit)
    monkeypatch.setattr(pheasy_jobs, "_force_fit_errors", fake_errors)

    kept = _fit_harmonic_force_constants(
        phonon=None,
        supercell_matrix=np.eye(3, dtype=int),
        symprec=1e-3,
        num_har=5,
        use_lasso=True,
        random_seed=103,
        disps=np.zeros((1, 1, 3)),
        forces=np.zeros((1, 1, 3)),
        dipole=True,
    )

    assert kept == expected_label
    assert seen == expected_calls
    assert Path("FORCE_CONSTANTS").read_text() == f"fc_BH_{born}"


def test_dipole_fit_polar_crystal(tmp_dir, caplog):
    """Wurtzite AlN with Born charges keeps the BHH fit with the dipole-dipole term.

    The Born charges and dielectric tensor are close to those of AlN, but the
    forces come from EMT. The test therefore checks which fit is kept and its
    error, not the physics of AlN.
    """
    structure = AseAtomsAdaptor.get_structure(bulk("AlN", "wurtzite", a=3.11, c=4.98))
    common = {**COMMON_KWARGS, "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}
    kwargs = {
        **common,
        "cal_anhar_fcs": False,
        "fcs_cutoff_radius": FCS_CUTOFF_RADIUS,
    }
    job = generate_phonon_displacements(
        structure=structure,
        num_displaced_supercells=0,
        displacement_anhar=0.03,
        num_disp_anhar=0,
        **kwargs,
    )
    responses = run_locally(job, create_folders=True, ensure_success=True)
    z_al = np.diag([2.6, 2.6, 2.7])
    born = [
        (z_al if site.specie.symbol == "Al" else -z_al).tolist() for site in structure
    ]
    job = generate_frequencies_eigenvectors(
        structure=structure,
        displacement_data=_emt_displacement_data(responses[job.uuid][1].output),
        born=born,
        epsilon_static=np.diag([4.3, 4.3, 4.5]).tolist(),
        # the EMT forces of AlN are not those of a real polar crystal, so this
        # test uses a looser error limit for the fits with rotational sum rules
        max_relative_error_ratio=3,
        **FIT_KWARGS,
        **kwargs,
    )
    with caplog.at_level("INFO", logger="atomate2.common.jobs.pheasy"):
        run_locally(job, create_folders=True, ensure_success=True)
    assert "Kept harmonic BHH with dipole fit" in caplog.text

    (fit_dir,) = (path.parent for path in Path.cwd().glob("job_*/born.fmt"))
    born_fmt = np.loadtxt(fit_dir / "born.fmt")
    assert born_fmt.shape == (15, 3)
    assert np.allclose(born_fmt[:3], np.diag([4.3, 4.3, 4.5]), atol=1e-6)

    phonon = _generate_phonon_object(structure, **common)
    sigma, _ = _force_fit_errors(
        fit_dir / "FORCE_CONSTANTS",
        phonon,
        np.load(fit_dir / "disp_matrix.npy"),
        np.load(fit_dir / "force_matrix.npy"),
    )
    assert sigma == pytest.approx(0.0499, abs=2e-3)


def test_force_fit_errors(tmp_dir):
    """Compute relative L2 error and RMSE for full and compact force constants."""
    kwargs = {**COMMON_KWARGS, "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}
    phonon = _generate_phonon_object(_cu_structure(), **kwargs)
    n_sc = len(phonon.supercell)

    fc = np.zeros((n_sc, n_sc, 3, 3))
    for idx in range(n_sc):
        fc[idx, idx] = 2.0 * np.eye(3)

    disps = np.zeros((2, n_sc, 3))
    disps[0, 0, 0] = 0.01
    disps[1, 1, 1] = -0.02
    residual = np.zeros((2, n_sc, 3))
    residual[0, 0, 0] = 0.004
    forces = -np.einsum("ijab,njb->nia", fc, disps) + residual

    expected_sigma = float(np.linalg.norm(residual) / np.linalg.norm(forces))
    expected_rmse = float(np.sqrt(np.mean(residual**2)))

    full_file = Path("FORCE_CONSTANTS_full")
    write_FORCE_CONSTANTS(fc, filename=full_file)
    sigma_full, rmse_full = _force_fit_errors(full_file, phonon, disps, forces)
    assert sigma_full == pytest.approx(expected_sigma, rel=1e-6)
    assert rmse_full == pytest.approx(expected_rmse, rel=1e-6)

    compact_file = Path("FORCE_CONSTANTS_compact")
    compact_fc = full_fc_to_compact_fc(phonon.primitive, fc)
    write_FORCE_CONSTANTS(
        compact_fc, filename=compact_file, p2s_map=phonon.primitive.p2s_map
    )
    sigma_compact, rmse_compact = _force_fit_errors(compact_file, phonon, disps, forces)
    assert sigma_compact == pytest.approx(expected_sigma, rel=1e-6)
    assert rmse_compact == pytest.approx(expected_rmse, rel=1e-6)

    zero_sigma, zero_rmse = _force_fit_errors(
        full_file, phonon, np.zeros_like(disps), np.zeros_like(forces)
    )
    assert zero_sigma == 0.0
    assert zero_rmse == 0.0

    inf_sigma, inf_rmse = _force_fit_errors(
        full_file, phonon, disps, np.zeros_like(forces)
    )
    assert math.isinf(inf_sigma)
    assert inf_rmse > 0.0


def test_check_lasso_alpha(tmp_dir):
    log_file = Path("pheasy_anharmonic_fit.log")

    log_file.write_text("- alpha_min: 1e-12\n- alpha_opt: 2.947052e-09\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_lasso_alpha(log_file, alpha_min=-12)

    log_file.write_text("- alpha_min: 1e-12\n- alpha_opt: 1.000000e-12\n")
    with pytest.warns(UserWarning, match="on the lower bound"):
        _check_lasso_alpha(log_file, alpha_min=-12)

    log_file.write_text("- alpha_max: 1e-2\n- alpha_opt: 1.000000e-02\n")
    with pytest.warns(UserWarning, match="on the upper bound"):
        _check_lasso_alpha(log_file, alpha_min=-12)

    log_file.write_text("Fitting force constants via the ordinary least-square.\n")
    with pytest.raises(RuntimeError, match="No LASSO alpha"):
        _check_lasso_alpha(log_file, alpha_min=-12)

    log_file.unlink()
    with pytest.raises(FileNotFoundError, match="exited without writing"):
        _check_lasso_alpha(log_file, alpha_min=-12)


def test_anharmonic_fit_cocktail_and_one_shot(tmp_dir):
    structure = _cu_structure()
    anhar_kwargs = {
        "cal_anhar_fcs": True,
        "fcs_cutoff_radius": FCS_CUTOFF_RADIUS,
        "anhar_fit_methods": ["cocktail", "one-shot"],
    }

    job = generate_phonon_displacements(
        structure=structure,
        num_displaced_supercells=0,
        displacement_anhar=0.03,
        num_disp_anhar=0,
        **anhar_kwargs,
        **COMMON_KWARGS,
    )
    responses = run_locally(job, create_folders=True, ensure_success=True)
    displacements = responses[job.uuid][1].output
    # one finite displacement for fcc Cu, the anharmonic set at its floor of
    # 20, then the undisplaced supercell
    assert len(displacements) == 1 + 20 + 1

    # the converged cocktail fit picks a penalty of about 1e-12, the default
    # lower bound, so the bound is lowered to keep the penalty inside the
    # search. In local runs the force constants did not change with the bound.
    job = generate_frequencies_eigenvectors(
        structure=structure,
        displacement_data=_emt_displacement_data(displacements),
        anhar_alpha_min=-14,
        **anhar_kwargs,
        **FIT_KWARGS,
        **COMMON_KWARGS,
    )
    # a LASSO penalty on either bound of the search fails the test
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The LASSO penalty")
        run_locally(job, create_folders=True, ensure_success=True)

    (fit_dir,) = (path.parent for path in Path.cwd().glob("job_*/fc3.hdf5"))
    one_shot_dir = fit_dir / "one_shot"

    # both fits used LASSO
    for folder in (fit_dir, one_shot_dir):
        log = (folder / "pheasy_anharmonic_fit.log").read_text()
        assert "coordinate descent LASSO" in log

    # the one-shot fc2 agrees with the harmonic fc2, which it does not overwrite
    harmonic_fc2 = np.abs(parse_FORCE_CONSTANTS(fit_dir / "FORCE_CONSTANTS")).max()
    assert _max_abs_fc(one_shot_dir / "fc2.hdf5", "fc2") == pytest.approx(
        harmonic_fc2, rel=0.05
    )

    # third-order force constants in eV/A^3. With 20 supercells, the one-shot
    # value changed by about 10 percent with the LASSO seed in local runs,
    # while the cocktail value did not, so only the cocktail value is pinned.
    cocktail_fc3 = _max_abs_fc(fit_dir / "fc3.hdf5", "fc3")
    assert cocktail_fc3 == pytest.approx(4.551, rel=0.02)
    assert _max_abs_fc(one_shot_dir / "fc3.hdf5", "fc3") == pytest.approx(
        cocktail_fc3, rel=0.15
    )


def test_anharmonic_fit_fourth_order(tmp_dir):
    """The fourth-order fit runs and writes fc4."""
    structure = _cu_structure()
    anhar_kwargs = {
        "cal_anhar_fcs": True,
        "fcs_cutoff_radius": FCS_CUTOFF_RADIUS,
        "anhar_max_order": 4,
        "anhar_fit_methods": ["cocktail"],
    }

    job = generate_phonon_displacements(
        structure=structure,
        num_displaced_supercells=0,
        # the workflow default. At 0.03 A, cross-validation chose the lowest
        # penalty, 1e-12.
        displacement_anhar=0.08,
        num_disp_anhar=20,
        **anhar_kwargs,
        **COMMON_KWARGS,
    )
    responses = run_locally(job, create_folders=True, ensure_success=True)
    displacements = responses[job.uuid][1].output

    job = generate_frequencies_eigenvectors(
        structure=structure,
        displacement_data=_emt_displacement_data(displacements),
        **anhar_kwargs,
        **FIT_KWARGS,
        **COMMON_KWARGS,
    )
    # a LASSO penalty on either bound of the search fails the test
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The LASSO penalty")
        run_locally(job, create_folders=True, ensure_success=True)

    (fit_dir,) = (path.parent for path in Path.cwd().glob("job_*/fc4.hdf5"))
    assert (fit_dir / "FORCE_CONSTANTS_4TH").exists()
    assert (
        "coordinate descent LASSO"
        in (fit_dir / "pheasy_anharmonic_fit.log").read_text()
    )

    # force constants in eV/A^3 and eV/A^4
    assert _max_abs_fc(fit_dir / "fc3.hdf5", "fc3") == pytest.approx(4.601, rel=0.02)
    assert _max_abs_fc(fit_dir / "fc4.hdf5", "fc4") == pytest.approx(48.92, rel=0.05)
