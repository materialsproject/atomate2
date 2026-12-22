"""Tests for VibroML soft-mode following with VASP (mock VASP)."""

import pytest
from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore
from pymatgen.core.structure import Structure

pytest.importorskip("vibroml.api")

from atomate2.vasp.flows.phonons import PhononMaker
from atomate2.vasp.flows.vibroml import GASoftModeMaker, SoftModeFollowingMaker
from atomate2.vasp.jobs.core import TightRelaxMaker


def _phonon_maker() -> PhononMaker:
    # same settings as the Si phonon test with force constants (Si_phonons_1)
    return PhononMaker(
        min_length=3.0,
        bulk_relax_maker=None,
        static_energy_maker=None,
        born_maker=None,
        use_symmetrized_structure="primitive",
        kpath_scheme="seekpath",
        phonon_doc_schema="emmet",
        generate_frequencies_eigenvectors_kwargs={"tstep": 100},
        create_thermal_displacements=False,
        store_force_constants=True,
    )


@pytest.mark.parametrize("maker_cls", [SoftModeFollowingMaker, GASoftModeMaker])
def test_stable_si_stops_at_once(
    mock_vasp, clean_dir, si_structure: Structure, maker_cls
):
    ref_paths = {"phonon static 1/1": "Si_phonons_1/phonon_static_1_1"}
    fake_run_vasp_kwargs = {"phonon static 1/1": {"incar_settings": ["NSW", "ISMEAR"]}}
    mock_vasp(ref_paths, fake_run_vasp_kwargs)

    flow = maker_cls(phonon_maker=_phonon_maker()).make(si_structure)

    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    run_locally(flow, store=store, create_folders=True, ensure_success=True)
    doc = flow.output.resolve(store)
    assert doc.stop_reason == "stable"
    assert doc.is_dynamically_stable
    assert len(doc.iterations) == 1
    assert doc.iterations[0].candidates == []


@pytest.mark.parametrize("maker_cls", [SoftModeFollowingMaker, GASoftModeMaker])
def test_default_makers(maker_cls):
    maker = maker_cls()
    assert isinstance(maker.phonon_maker, PhononMaker)
    assert maker.phonon_maker.store_force_constants
    assert isinstance(maker.relax_maker, TightRelaxMaker)
    assert maker.name.startswith("VASP")
