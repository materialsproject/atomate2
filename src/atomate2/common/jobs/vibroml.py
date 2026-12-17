"""Jobs for the VibroML dynamical-stability analysis of phonons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from jobflow import job
from phonopy import Phonopy
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure

from atomate2.common.schemas.vibroml import PhononStabilityDoc

if TYPE_CHECKING:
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
