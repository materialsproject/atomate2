"""Jobs for the VibroML dynamical-stability analysis of phonons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from jobflow import Flow, Response, job
from phonopy import Phonopy
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure

from atomate2.common.schemas.vibroml import PhononStabilityDoc

if TYPE_CHECKING:
    from jobflow import Maker
    from pymatgen.core import Structure

    from atomate2.common.schemas.phonons import PhononBSDOSDoc


def get_phonopy_from_phonon_doc(phonon_doc: PhononBSDOSDoc) -> Phonopy:
    """Rebuild a phonopy object with force constants from a phonon document.

    Parameters
    ----------
    phonon_doc: PhononBSDOSDoc
        Output of a phonon workflow run with ``store_force_constants=True``.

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
    phonon = Phonopy(
        get_phonopy_structure(phonon_doc.structure),
        supercell_matrix=phonon_doc.supercell_matrix,
        primitive_matrix=phonon_doc.primitive_matrix,
    )
    phonon.force_constants = np.array(
        getattr(
            phonon_doc.force_constants, "force_constants", phonon_doc.force_constants
        )
    )
    return phonon


@job(output_schema=PhononStabilityDoc)
def analyze_phonon_stability(
    phonon_doc: PhononBSDOSDoc,
    threshold: float = -0.1,
    q_mesh: tuple[int, int, int] | None = None,
    slab: bool = False,
) -> PhononStabilityDoc:
    """Analyse the dynamical stability of a phonon calculation with VibroML.

    Evaluates VibroML's stability metrics (soft fraction, I_curv, Omega_inst) on a
    uniform q-mesh and the frequencies at the high-symmetry points of the primitive
    cell, and returns the softest mode of each high-symmetry point below
    ``threshold`` with its eigenvector, for use in soft-mode following.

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

    phonon = get_phonopy_from_phonon_doc(phonon_doc)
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
