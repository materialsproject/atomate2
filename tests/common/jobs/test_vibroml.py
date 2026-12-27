"""Tests for the VibroML dynamical-stability analysis of phonons."""

import json

import numpy as np
import pytest
from jobflow import run_locally
from monty.json import MontyDecoder, jsanitize
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

pytest.importorskip("vibroml.api")

from ase.calculators.emt import EMT
from phonopy import Phonopy
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure

from atomate2.common.jobs.vibroml import (
    analyze_phonon_stability,
    get_phonopy_from_phonon_doc,
)
from atomate2.common.schemas.phonons import ForceConstants, PhononBSDOSDoc
from atomate2.common.schemas.vibroml import PhononStabilityDoc


def _emt_phonon_doc(structure: Structure, supercell: list[int]) -> PhononBSDOSDoc:
    """Phonon document with EMT force constants (stands in for a phonon workflow)."""
    phonon = Phonopy(
        get_phonopy_structure(structure),
        supercell_matrix=np.diag(supercell),
        primitive_matrix=np.eye(3),
    )
    phonon.generate_displacements(distance=0.01)
    forces = []
    for cell in phonon.supercells_with_displacements:
        atoms = AseAtomsAdaptor.get_atoms(get_pmg_structure(cell))
        atoms.calc = EMT()
        forces.append(atoms.get_forces())
    phonon.forces = forces
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    return PhononBSDOSDoc(
        structure=structure,
        supercell_matrix=np.diag(supercell).tolist(),
        primitive_matrix=np.eye(3).tolist(),
        force_constants=ForceConstants(phonon.force_constants.tolist()),
    )


@pytest.fixture(scope="module")
def stable_doc():
    # fcc Cu at the EMT lattice constant (primitive cell)
    structure = Structure(
        Lattice([[0, 1.805, 1.805], [1.805, 0, 1.805], [1.805, 1.805, 0]]),
        ["Cu"],
        [[0, 0, 0]],
    )
    return _emt_phonon_doc(structure, [4, 4, 4])


@pytest.fixture(scope="module")
def unstable_doc():
    # simple-cubic Cu: unstable at M and X
    structure = Structure(Lattice.cubic(2.40), ["Cu"], [[0, 0, 0]])
    return _emt_phonon_doc(structure, [4, 4, 4])


def test_stable_structure(stable_doc, clean_dir):
    response = run_locally(
        analyze_phonon_stability(stable_doc), create_folders=True, ensure_success=True
    )
    doc = next(iter(response.values()))[1].output
    assert isinstance(doc, PhononStabilityDoc)
    assert doc.is_dynamically_stable
    assert doc.soft_modes == []
    assert doc.soft_fraction == 0
    assert doc.min_frequency_special_points > -0.1
    assert set(doc.special_points) == {"G", "K", "L", "U", "W", "X"}


def test_unstable_structure(unstable_doc, clean_dir):
    response = run_locally(
        analyze_phonon_stability(unstable_doc, threshold=-0.1),
        create_folders=True,
        ensure_success=True,
    )
    doc = next(iter(response.values()))[1].output
    assert not doc.is_dynamically_stable
    assert doc.soft_fraction > 0
    labels = [m.label for m in doc.soft_modes]
    assert labels[:2] == ["M", "X"]
    freqs = [m.frequency for m in doc.soft_modes]
    assert freqs == sorted(freqs)
    assert freqs[0] == pytest.approx(doc.special_points["M"].frequencies[0])
    m_mode = doc.soft_modes[0]
    assert m_mode.eigenvector.shape == (1, 3)
    assert m_mode.supercell == [2, 2, 1]
    assert doc.soft_bands[0] == m_mode
    assert all(m.frequency < -0.1 for m in doc.soft_bands)

    # the GA's second-mode replacement pool: all soft bands, none in iteration 1
    from atomate2.forcefields.flows.vibroml import GASoftModeMaker

    maker = GASoftModeMaker.from_force_field_name(
        {"@module": "ase.calculators.emt", "@callable": "EMT"}
    )
    assert maker._ga_pool(doc, 1) == []  # noqa: SLF001
    pool = maker._ga_pool(doc, 2)  # noqa: SLF001
    assert [(m["label"], m["band_index"]) for m in pool] == [
        (m.label, m.band_index) for m in doc.soft_bands
    ]
    # the document survives jobflow's storage path (jsanitize -> JSON -> decode)
    stored = json.loads(json.dumps(jsanitize(doc, strict=True, allow_bson=True)))
    restored = PhononStabilityDoc.model_validate(MontyDecoder().process_decoded(stored))
    assert restored.soft_modes == doc.soft_modes
    np.testing.assert_allclose(restored.soft_modes[0].eigenvector, m_mode.eigenvector)


def test_missing_force_constants():
    doc = PhononBSDOSDoc(
        structure=Structure(Lattice.cubic(3), ["Cu"], [[0, 0, 0]]),
        supercell_matrix=np.eye(3).tolist(),
        primitive_matrix=np.eye(3).tolist(),
    )
    with pytest.raises(ValueError, match="store_force_constants"):
        get_phonopy_from_phonon_doc(doc)


def test_analysis_on_the_unit_cell_of_the_calculation(clean_dir):
    # a conventional cell is analysed as given (as VibroML does with its input),
    # even when the phonon document's primitive cell is smaller
    structure = Structure(
        Lattice.cubic(3.61),
        ["Cu"] * 4,
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    doc = _emt_phonon_doc(structure, [2, 2, 2])
    doc.primitive_matrix = [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    response = run_locally(
        analyze_phonon_stability(doc, q_mesh=(4, 4, 4)),
        create_folders=True,
        ensure_success=True,
    )
    result = next(iter(response.values()))[1].output
    assert len(result.structure) == 4
    assert result.q_mesh == [4, 4, 4]
    assert result.is_dynamically_stable


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"supercell_matrix": None}, "no supercell_matrix"),
        ({"supercell_matrix": [[1, 0], [0, 1]]}, r"shape \(2, 2\), not \(3, 3\)"),
        ({"supercell_matrix": np.zeros((3, 3)).tolist()}, "singular"),
        ({"primitive_matrix": None}, "no primitive_matrix"),
        (
            {"force_constants": ForceConstants(np.zeros((1, 2, 3, 3)).tolist())},
            "do not match the supercell of 64 atoms",
        ),
    ],
)
def test_malformed_phonon_document(unstable_doc, update, message):
    with pytest.raises(ValueError, match=message):
        get_phonopy_from_phonon_doc(unstable_doc.model_copy(update=update))


def test_primitive_matrix_not_needed_for_the_unit_cell(unstable_doc):
    doc = unstable_doc.model_copy(update={"primitive_matrix": None})
    phonon = get_phonopy_from_phonon_doc(doc, unit_cell_as_primitive=True)
    assert len(phonon.primitive) == 1


def test_stability_document_with_missing_values():
    structure = Structure(Lattice.cubic(2.40), ["Cu"], [[0, 0, 0]])
    empty = PhononStabilityDoc.from_vibroml(
        structure, {"metrics": {}, "special_points": {}}, threshold=-0.1, slab=False
    )
    assert empty.is_dynamically_stable is None
    assert empty.min_frequency_special_points is None
    assert empty.soft_modes == []
    partial = PhononStabilityDoc.from_vibroml(
        structure, {"metrics": {"omega_min": -0.5}}, threshold=-0.1, slab=False
    )
    assert partial.is_dynamically_stable is False
