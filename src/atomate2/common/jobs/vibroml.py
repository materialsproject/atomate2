"""Jobs for the VibroML dynamical-stability analysis of phonons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from jobflow import Flow, Response, job
from phonopy import Phonopy
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure
from pymatgen.util.due import Doi, due

from atomate2.common.schemas.vibroml import MDStabilityDoc, PhononStabilityDoc

if TYPE_CHECKING:
    from ase import Atoms
    from jobflow import Maker
    from pymatgen.core import Structure

    from atomate2.common.schemas.phonons import PhononBSDOSDoc


def get_phonopy_from_phonon_doc(
    phonon_doc: PhononBSDOSDoc, unit_cell_as_primitive: bool = False
) -> Phonopy:
    """Rebuild a phonopy object with force constants from a phonon document.

    Parameters
    ----------
    phonon_doc: PhononBSDOSDoc
        Output of a phonon workflow run with ``store_force_constants=True``.
    unit_cell_as_primitive: bool
        Use the document's unit cell as phonopy's primitive cell instead of the
        document's primitive cell.

    Returns
    -------
    Phonopy
        Phonopy object on the document's unit cell, supercell and primitive cell.
    """
    if phonon_doc.force_constants is None:
        raise ValueError(
            "The phonon document has no force constants; "
            "run the phonon workflow with store_force_constants=True."
        )
    supercell_matrix = _cell_matrix(phonon_doc.supercell_matrix, "supercell_matrix")
    if abs(np.linalg.det(supercell_matrix)) < 0.5:
        raise ValueError("The supercell_matrix of the phonon document is singular.")
    primitive_matrix = (
        np.eye(3)
        if unit_cell_as_primitive
        else _cell_matrix(phonon_doc.primitive_matrix, "primitive_matrix")
    )
    raw = getattr(
        phonon_doc.force_constants, "force_constants", phonon_doc.force_constants
    )
    try:
        force_constants = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("The force constants are not numeric.") from exc
    n_super = round(len(phonon_doc.structure) * abs(np.linalg.det(supercell_matrix)))
    shape = force_constants.shape
    if (
        len(shape) != 4
        or shape[2:] != (3, 3)
        or shape[1] != n_super
        or shape[0] == 0
        or n_super % shape[0]
    ):
        raise ValueError(
            f"Force constants of shape {shape} do not match the supercell of "
            f"{n_super} atoms; expected ({n_super}, {n_super}, 3, 3), or (n, "
            f"{n_super}, 3, 3) for compact force constants."
        )
    phonon = Phonopy(
        get_phonopy_structure(phonon_doc.structure),
        supercell_matrix=supercell_matrix,
        primitive_matrix=primitive_matrix,
    )
    phonon.force_constants = force_constants
    return phonon


def _cell_matrix(matrix: Any, name: str) -> np.ndarray:
    """Return a 3x3 cell matrix of the phonon document, or raise a clear error."""
    if matrix is None:
        raise ValueError(f"The phonon document has no {name}.")
    try:
        matrix = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The {name} of the phonon document is not numeric.") from exc
    if matrix.shape != (3, 3):
        raise ValueError(
            f"The {name} of the phonon document has shape {matrix.shape}, not (3, 3)."
        )
    return matrix


@due.dcite(Doi("10.48550/arXiv.2604.27685"), description="VibroML")
@job(output_schema=PhononStabilityDoc)
def analyze_phonon_stability(
    phonon_doc: PhononBSDOSDoc,
    threshold: float = -0.1,
    q_mesh: tuple[int, int, int] | None = None,
    slab: bool = False,
) -> PhononStabilityDoc:
    """Analyse the dynamical stability of a phonon calculation with VibroML.

    Evaluates VibroML's stability metrics (soft fraction, I_curv, Omega_inst) on a
    uniform q-mesh and the frequencies at the high-symmetry points, and returns the
    softest mode of each high-symmetry point below ``threshold`` with its
    eigenvector, for use in soft-mode following. As VibroML does with its input
    structure, the analysis is on the unit cell of the phonon calculation
    (``phonon_doc.structure``), not on phonopy's primitive cell: q-mesh, special
    points and eigenvectors refer to that cell.

    Parameters
    ----------
    phonon_doc: PhononBSDOSDoc
        Output of a phonon workflow run with ``store_force_constants=True``.
    threshold: float
        Frequency below which a mode counts as soft, in THz.
    q_mesh: tuple[int, int, int] | None
        q-mesh for the metrics. Default: VibroML's adaptive mesh.
    slab: bool
        Treat the structure as a 2D slab with vacuum along the third cell vector
        (2D q-mesh and high-symmetry points).

    Returns
    -------
    PhononStabilityDoc
        The stability metrics, high-symmetry frequencies and soft modes.
    """
    from importlib.metadata import version

    from vibroml.api import analyze_stability, phonons_from_phonopy

    phonon = get_phonopy_from_phonon_doc(phonon_doc, unit_cell_as_primitive=True)
    analysis = analyze_stability(
        phonons_from_phonopy(phonon), threshold_thz=threshold, q_mesh=q_mesh, slab=slab
    )
    return PhononStabilityDoc.from_vibroml(
        structure=get_pmg_structure(phonon.primitive),
        analysis=analysis,
        threshold=threshold,
        slab=slab,
        vibroml_version=version("vibroml"),
    )


@job
def generate_soft_mode_structures(
    stability_doc: PhononStabilityDoc,
    amplitudes: tuple[float, ...] = (0.1, 0.3),
    max_soft_modes: int = 2,
    max_atoms: int | None = 200,
) -> list[dict]:
    """Displace the structure along its soft modes.

    For each of the ``max_soft_modes`` softest modes, a supercell commensurate with
    the mode's q-point is displaced along the mode, once per amplitude and in both
    directions (+u and -u differ in structures without inversion symmetry).

    Parameters
    ----------
    stability_doc: PhononStabilityDoc
        Output of ``analyze_phonon_stability``.
    amplitudes: tuple[float, ...]
        Largest atomic displacement of each distortion, in Angstrom; each is applied
        with both signs.
    max_soft_modes: int
        Number of soft modes to follow, softest first.
    max_atoms: int | None
        Modes whose commensurate supercell has more atoms are skipped.

    Returns
    -------
    list[dict]
        One dict per distorted structure: structure, label, q_point, band_index,
        frequency, amplitude (negative for -u), supercell.
    """
    from vibroml.api import displace_along_modes

    atoms = AseAtomsAdaptor.get_atoms(stability_doc.structure)
    candidates = []
    for mode in stability_doc.soft_modes[:max_soft_modes]:
        if max_atoms is not None and len(atoms) * np.prod(mode.supercell) > max_atoms:
            continue
        eigenvector = mode.eigenvector / np.abs(mode.eigenvector).max()
        displacement = {"raw_displacements": eigenvector, "coordinate": mode.q_point}
        for amplitude in [sign * a for a in amplitudes for sign in (1, -1)]:
            distorted = displace_along_modes(
                atoms, [displacement], amplitude, 0.0, mode.supercell
            )
            candidates.append(
                {
                    "structure": AseAtomsAdaptor.get_structure(distorted),
                    "label": mode.label,
                    "q_point": mode.q_point,
                    "band_index": mode.band_index,
                    "frequency": mode.frequency,
                    "amplitude": amplitude,
                    "supercell": mode.supercell,
                }
            )
    return candidates


@job
def run_soft_mode_relaxations(
    candidates: list[dict], reference_structure: Structure | None, relax_maker: Maker
) -> Response:
    """Relax the distorted structures and, as energy reference, the undistorted one.

    Parameters
    ----------
    candidates: list[dict]
        Output of ``generate_soft_mode_structures``.
    reference_structure: Structure | None
        The undistorted structure, relaxed with the same settings; None to skip
        (reference_energy_per_atom is then None).
    relax_maker: Maker
        Maker of the relaxations; its output must have ``output.energy_per_atom``
        and ``output.structure`` (true for atomate2 VASP and ASE/force-field task
        documents).

    Returns
    -------
    Response
        Replaced by the relaxations; output: reference_energy_per_atom,
        energies_per_atom and structures (one per candidate).
    """
    jobs = []
    if reference_structure is not None:
        reference = relax_maker.make(reference_structure)
        reference.append_name(" soft-mode reference")
        jobs.append(reference)
    energies, structures = [], []
    for i, candidate in enumerate(candidates):
        relax = relax_maker.make(candidate["structure"])
        relax.append_name(f" soft-mode {candidate['label']} {i + 1}")
        jobs.append(relax)
        energies.append(relax.output.output.energy_per_atom)
        structures.append(relax.output.output.structure)
    outputs = {
        "reference_energy_per_atom": (
            None
            if reference_structure is None
            else reference.output.output.energy_per_atom
        ),
        "energies_per_atom": energies,
        "structures": structures,
    }
    return Response(replace=Flow(jobs, outputs))


def _trajectory_frames(md_doc: Any) -> list[Atoms]:
    """Frames of the trajectory of an ASE MD task document, with their energies."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from atomate2.ase.schemas import AseObject

    objects = md_doc.objects or {}
    trajectory = objects.get(AseObject.TRAJECTORY, objects.get("trajectory"))
    if trajectory is None:
        raise ValueError(
            "The MD task document has no trajectory; run the MD with "
            "store_trajectory other than 'no'."
        )
    if hasattr(trajectory, "to_pmg"):  # emmet AtomTrajectory
        trajectory = trajectory.to_pmg(frame_props=("energy",))
    frames = []
    for i in range(len(trajectory)):
        atoms = AseAtomsAdaptor.get_atoms(trajectory.get_structure(i))
        energy = (trajectory.frame_properties or [{}] * len(trajectory))[i].get(
            "energy"
        )
        if energy is not None:
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
        frames.append(atoms)
    return frames


@due.dcite(Doi("10.48550/arXiv.2604.27685"), description="VibroML")
@job(output_schema=MDStabilityDoc, data=["averaged_structure"])
def analyze_md_stability(
    md_doc: Any,
    supercell: Structure,
    structure: Structure,
    supercell_matrix: list[int],
    temperature: float,
    pressure: float,
    time_step: float,
    traj_interval: int,
    slab: bool = False,
    rmsd_threshold: float = 1.0,
    volume_threshold: float = 6.0,
    rdf_threshold: float = 0.5,
) -> MDStabilityDoc:
    """Stability verdict of a production MD run with VibroML.

    Parameters
    ----------
    md_doc: AseStructureTaskDoc
        Output of the production MD job, with its trajectory.
    supercell: Structure
        The MD supercell before the run (reference of the RMSD).
    structure: Structure
        The structure the supercell was built from (reference of the RDF and the
        space group).
    supercell_matrix: list[int]
        Diagonal of the supercell matrix (recorded in the document).
    temperature, pressure: float
        Temperature (K) and pressure (GPa) of the run (recorded in the document).
    time_step: float
        MD time step (fs).
    traj_interval: int
        Steps between trajectory frames.
    slab: bool
        Whether the run kept the third cell vector fixed (recorded in the document).
    rmsd_threshold, volume_threshold, rdf_threshold: float
        Thresholds of the criteria (A, %, correlation); VibroML's defaults.

    Returns
    -------
    MDStabilityDoc
        The verdict, the criteria and the metrics behind them.
    """
    from importlib.metadata import version

    from vibroml.api import md_stability

    frames = _trajectory_frames(md_doc)
    res = md_stability(
        frames,
        AseAtomsAdaptor.get_atoms(supercell),
        AseAtomsAdaptor.get_atoms(structure),
        timestep_fs=time_step,
        sampling_interval=traj_interval,
        rmsd_threshold=rmsd_threshold,
        volume_threshold=volume_threshold,
        rdf_threshold=rdf_threshold,
    )
    sweep = res["symmetry"]["matches"] or []
    return MDStabilityDoc.from_structure(
        meta_structure=structure,
        structure=structure,
        supercell_matrix=list(supercell_matrix),
        temperature=temperature,
        pressure=pressure,
        slab=slab,
        production_time=(len(frames) - 1) * traj_interval * time_step / 1000,
        verdict=res["verdict"],
        is_stable=res["verdict"] == "STABLE",
        confidence=res["confidence"],
        criteria=res["criteria"],
        reasoning=res["reasoning"],
        thresholds={
            "rmsd": rmsd_threshold,
            "volume": volume_threshold,
            "rdf": rdf_threshold,
        },
        **res["metrics"],
        initial_space_group=res["symmetry"]["initial_sg_symbol"],
        symmetry_sweep=[{k: _plain(v) for k, v in m.items()} for m in sweep],
        **(res["energy"] or {}),
        averaged_structure=AseAtomsAdaptor.get_structure(res["averaged_structure"]),
        vibroml_version=version("vibroml"),
    )


def _plain(value: Any) -> Any:
    """Python scalar of a numpy scalar."""
    return value.item() if hasattr(value, "item") else value
