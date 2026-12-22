"""Tests for soft-mode following with VibroML (EMT stands in for a force field)."""

import numpy as np
import pytest
from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

pytest.importorskip("vibroml.api")

from atomate2.common.schemas.vibroml import SoftModeFollowingDoc
from atomate2.forcefields.flows.vibroml import (
    GASoftModeMaker,
    MDStabilityMaker,
    SoftModeFollowingMaker,
)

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


def _emt_ga_maker(**kwargs) -> GASoftModeMaker:
    return GASoftModeMaker.from_force_field_name(
        EMT, phonon_kwargs={"min_length": 8.0}, **kwargs
    )


def test_ga_search(clean_dir):
    sc_cu = Structure(Lattice.cubic(2.40), ["Cu"], [[0, 0, 0]])
    settings = {
        "population_size": 12,
        "num_offspring": 6,
        # starting grid of 2 individuals, filled with random ones up to 12
        "initial_displacement_scales": (1.0,),
        "initial_cell_scales": (0.0,),
        "initial_mode2_ratios": (0.0, 0.25),
        "generations": 2,
        "max_iterations": 1,
        "seed": 7,
    }
    doc = _output(_emt_ga_maker(**settings).make(sc_cu))

    first = doc.iterations[0]
    generations = [c.generation for c in first.candidates]
    # unphysical cell transformations are dropped before relaxation
    assert 0 < generations.count(1) <= 12
    assert 0 < generations.count(2) <= 6
    assert all(c.ga_parameters is not None for c in first.candidates)
    assert {c.label for c in first.candidates} == {"M"}  # softest feasible mode
    # as in VibroML, the second mode is not replaced in the first iteration
    assert not any(c.ga_parameters["replaced_mode"] for c in first.candidates)

    lower = [c for c in first.candidates if c.status == "lower"]
    assert lower
    selected = first.candidates[first.selected_candidate]
    assert selected.energy_per_atom == min(c.energy_per_atom for c in lower)
    # the elite of generation 1 is carried into generation 2
    assert any(
        c.generation == 2 and c.ga_parameters == selected.ga_parameters
        for c in first.candidates
    ) or (selected.generation == 2)

    # the same seed gives the same search
    again = _output(_emt_ga_maker(**settings).make(sc_cu))
    assert [c.ga_parameters for c in again.iterations[0].candidates] == [
        c.ga_parameters for c in first.candidates
    ]


def test_decomposed_structures_labelled_or_excluded():
    # a Cu slab split in two by a 3 A gap: two fragments, 3 A thicker
    pristine = Structure(
        Lattice.tetragonal(2.55, 30),
        ["Cu"] * 4,
        [[0, 0, 0.40], [0.5, 0.5, 0.46], [0, 0, 0.52], [0.5, 0.5, 0.58]],
    )
    split = pristine.copy()
    for i in (2, 3):
        split.translate_sites([i], [0, 0, 0.1])
    candidate = {
        "structure": split,
        "label": "M",
        "q_point": [0.5, 0.5, 0],
        "band_index": 0,
        "frequency": -1.0,
        "supercell": [1, 1, 1],
    }
    relaxations = {"energies_per_atom": [-0.01], "structures": [split]}
    maker = _emt_ga_maker(slab=True)

    [kept] = maker._classify([candidate], relaxations, 0.0, pristine)  # noqa: SLF001
    assert kept.status == "lower"  # by default a label only
    assert kept.structure_class == "decomposed"
    assert len(kept.structure_class_reasons) == 2  # fragments and thickness

    [excluded] = maker._classify(  # noqa: SLF001
        [candidate], relaxations, 0.0, pristine, exclude_decomposed=True
    )
    assert (excluded.status, excluded.exclusion_reason) == ("excluded", "decomposed")


def test_md_stability_of_fcc_cu(clean_dir):
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor

    fcc_cu = AseAtomsAdaptor.get_structure(bulk("Cu", "fcc", a=3.61, cubic=True))
    # 0.5 ps: 50 NVT steps (heating), 50 NPT steps, 400 production steps
    maker = MDStabilityMaker(
        force_field_name=EMT, supercell_matrix=(3, 3, 3), time=0.5, seed=1
    )
    flow = maker.make(fcc_cu)
    assert [j.name for j in flow.jobs] == [
        "force field MD stability NVT heating",
        "force field MD stability NPT equilibration",
        "force field MD stability NPT production",
        "analyze_md_stability",
    ]
    heating = flow.jobs[0].maker.temperature
    assert heating[0] == 1.0  # linear heating over 35 steps (70% of 50)
    assert heating[35] == 300.0
    assert heating[-1] == 300.0

    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    run_locally(flow, store=store, create_folders=True, ensure_success=True)
    doc = flow.output.resolve(store)
    # the verdict of so small and short a run is borderline (RDF and symmetry);
    # the run itself must be stable in RMSD and volume
    assert doc.verdict in ("STABLE", "UNSTABLE")
    assert set(doc.criteria) == {
        "rmsd_stable",
        "volume_stable",
        "rdf_stable",
        "symmetry_stable",
    }
    assert doc.criteria["rmsd_stable"]
    assert doc.criteria["volume_stable"]
    assert doc.initial_space_group == "Fm-3m"
    assert doc.production_time == pytest.approx(0.4)
    assert 0.05 < doc.rmsd_mean < 0.3
    assert len(doc.averaged_structure) == 108

    # the production continues from the velocities of the equilibration
    equilibrated = flow.jobs[1].output.resolve(store).output.structure
    production = flow.jobs[2].output.resolve(store)
    temperatures = [
        f["temperature"] for f in production.objects["trajectory"].frame_properties
    ]
    assert temperatures[0] == pytest.approx(
        equilibrated.to_ase_atoms().get_temperature(), rel=0.05
    )
    assert 100 < np.mean(temperatures) < 500


def test_md_stability_slab_keeps_vacuum_axis(clean_dir):
    slab = Structure(
        Lattice.hexagonal(2.55, 30),
        ["Cu"] * 3,
        [[0, 0, 0.42], [1 / 3, 2 / 3, 0.48], [2 / 3, 1 / 3, 0.54]],
    )
    maker = MDStabilityMaker(
        force_field_name=EMT, supercell_matrix=(3, 3, 1), time=0.3, slab=True
    )
    doc = _output(maker.make(slab))
    assert doc.slab
    # the barostat does not act along the vacuum axis
    assert doc.averaged_structure.lattice.c == pytest.approx(30, abs=1e-6)


def test_slab_keeps_vacuum_axis(clean_dir):
    # three-layer Cu(111) slab, 30 A along the vacuum axis
    slab = Structure(
        Lattice.hexagonal(2.55, 30),
        ["Cu"] * 3,
        [[0, 0, 0.42], [1 / 3, 2 / 3, 0.48], [2 / 3, 1 / 3, 0.54]],
    )
    maker = _emt_maker(
        slab=True,
        relax_kwargs={"fmax": 1e-3, "filter_kwargs": {"scalar_pressure": 0.0}},
        max_iterations=1,
        amplitudes=(0.1,),
    )
    assert maker.slab
    mask = [1, 1, 0, 0, 0, 1]
    # the user's filter settings are kept, the mask is added
    assert maker.relax_maker.relax_kwargs["filter_kwargs"] == {
        "scalar_pressure": 0.0,
        "mask": mask,
    }
    assert maker.phonon_maker.bulk_relax_maker.relax_kwargs["filter_kwargs"] == {
        "mask": mask
    }

    flow = maker.make(slab)
    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    run_locally(flow, store=store, create_folders=True, ensure_success=True)
    doc = flow.output.resolve(store)

    # the phonon supercell is repeated in-plane only
    supercells = [
        d["output"]["supercell_matrix"]
        for d in store.query({"output.supercell_matrix": {"$exists": True}})
        if "phonon_bandstructure" in d["output"]
    ]
    assert supercells
    for matrix in supercells:
        assert matrix[2] == [0, 0, 1]
        assert matrix[0][2] == matrix[1][2] == 0
    # no structure of the flow changes the vacuum axis
    for iteration in doc.iterations:
        assert iteration.structure.lattice.c == pytest.approx(30, abs=1e-6)
        assert iteration.structure.lattice.alpha == pytest.approx(90, abs=1e-6)
    assert doc.structure.lattice.c == pytest.approx(30, abs=1e-6)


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
