"""Tests for soft-mode following with VibroML (EMT stands in for a force field)."""

import pytest
from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

pytest.importorskip("vibroml.api")

from atomate2.common.schemas.vibroml import SoftModeFollowingDoc
from atomate2.forcefields.flows.vibroml import SoftModeFollowingMaker

# any ASE calculator can be given as a monty-style dict
EMT = {"@module": "ase.calculators.emt", "@callable": "EMT"}


def _emt_maker(**kwargs) -> SoftModeFollowingMaker:
    return SoftModeFollowingMaker.from_force_field_name(
        EMT, phonon_kwargs={"min_length": 8.0}, **kwargs
    )


def _output(flow) -> SoftModeFollowingDoc:
    # the following steps replace themselves; resolving through the store follows
    # the chain of replacements to the final document
    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    run_locally(flow, store=store, create_folders=True, ensure_success=True)
    return flow.output.resolve(store)


def test_stable_structure_stops_at_once(clean_dir):
    fcc_cu = Structure(
        Lattice([[0, 1.805, 1.805], [1.805, 0, 1.805], [1.805, 1.805, 0]]),
        ["Cu"],
        [[0, 0, 0]],
    )
    doc = _output(_emt_maker().make(fcc_cu))
    assert doc.stop_reason == "stable"
    assert doc.is_dynamically_stable
    assert len(doc.iterations) == 1
    assert doc.iterations[0].candidates == []


def test_unstable_structure_is_stabilised(clean_dir):
    # With EMT, simple-cubic Cu is unstable at M and X; following the soft modes
    # leads through bcc (unstable at X) to hcp, which is stable.
    sc_cu = Structure(Lattice.cubic(2.40), ["Cu"], [[0, 0, 0]])
    doc = _output(_emt_maker(max_iterations=2, amplitudes=(0.2,)).make(sc_cu))

    def space_group(structure):
        return SpacegroupAnalyzer(structure, symprec=1e-2).get_space_group_symbol()

    assert [space_group(it.structure) for it in doc.iterations] == [
        "Pm-3m",
        "Im-3m",
        "P6_3/mmc",
    ]
    first = doc.iterations[0]
    assert not first.is_dynamically_stable
    # softest mode first, each displaced along +u and -u
    assert [(c.label, c.amplitude) for c in first.candidates] == [
        ("M", 0.2),
        ("M", -0.2),
        ("X", 0.2),
        ("X", -0.2),
    ]
    assert all(c.status == "lower" for c in first.candidates)
    # every relaxed candidate is labelled against the initial structure
    assert all(
        c.structure_class in ("distortion", "reconstruction") for c in first.candidates
    )
    # the lowest-energy candidate is followed
    energies = [c.energy_per_atom for c in first.candidates]
    assert first.selected_candidate == energies.index(min(energies))

    assert doc.stop_reason == "stable"
    assert doc.is_dynamically_stable
    assert doc.final_stability.soft_modes == []
    assert doc.energy_change_per_atom < -0.4


def test_follow_from_existing_phonon_calculation(clean_dir):
    # a phonon workflow run earlier in the same flow is reused for iteration 1
    from jobflow import Flow

    from atomate2.forcefields.flows.phonons import PhononMaker

    sc_cu = Structure(Lattice.cubic(2.40), ["Cu"], [[0, 0, 0]])
    phonons = PhononMaker.from_force_field_name(EMT, min_length=8.0).make(sc_cu)
    maker = _emt_maker(max_iterations=1, amplitudes=(0.2,))
    following = maker.make_from_phonon_doc(phonons.output)
    # no phonon calculation of its own: the analysis and the following step only
    assert len(following.jobs) == 2
    assert following.jobs[0].name == "analyze_phonon_stability"
    doc = _output(Flow([phonons, following], following.output))
    first = doc.iterations[0]
    assert [m.label for m in first.soft_modes][:2] == ["M", "X"]
    assert first.selected_candidate is not None
    assert doc.energy_change_per_atom < 0
