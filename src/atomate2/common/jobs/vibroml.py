"""Jobs for the VibroML dynamical-stability analysis of phonons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from jobflow import job
from phonopy import Phonopy
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure
from pymatgen.util.due import Doi, due

from atomate2.common.schemas.vibroml import PhononStabilityDoc

if TYPE_CHECKING:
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
