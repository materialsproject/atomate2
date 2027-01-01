"""Test common MPMorph features / jobs."""

from dataclasses import dataclass
from shutil import which

import numpy as np
import pytest
from jobflow import Maker, job, run_locally
from pandas import DataFrame
from pymatgen.core import Composition

import atomate2.common.jobs.mpmorph
from atomate2.common.flows.mpmorph import EquilibriumVolumeMaker
from atomate2.common.jobs.mpmorph import (
    _get_average_volumes_file,
    _get_chem_env_key_from_composition,
    get_average_volume_from_db_cached,
    get_average_volume_from_mp,
    get_random_packed_structure,
)


@dataclass
class _DummyMDMaker(Maker):
    """Return a pressure that decreases with the volume and is zero at `v0`."""

    name: str = "md"
    v0: float = 1.0

    @job
    def make(self, structure, prev_dir=None):
        pressure = 1 - structure.volume / self.v0
        output = {"energy": 0.0, "stress": (pressure * np.eye(3)).tolist()}
        return {"structure": structure, "output": output}


@pytest.mark.parametrize(
    "initial_strain", [(-0.1, 0.2), [-0.1, 0.2], np.array([-0.1, 0.2])]
)
def test_equilibrium_volume_explicit_initial_strain(
    si_structure, memory_jobstore, initial_strain
):
    maker = EquilibriumVolumeMaker(
        md_maker=_DummyMDMaker(v0=si_structure.volume), initial_strain=initial_strain
    )

    eos_job = maker.make(si_structure)
    run_locally(eos_job, store=memory_jobstore, ensure_success=True)

    output = eos_job.output.resolve(memory_jobstore)
    assert output["working_outputs"]["relax"]["volume"] == pytest.approx(
        [si_structure.volume * (1 + strain) ** 3 for strain in (-0.1, 0.05, 0.2)]
    )


def test_equilibrium_volume_wrong_length_initial_strain(si_structure):
    maker = EquilibriumVolumeMaker(
        md_maker=_DummyMDMaker(), initial_strain=(-0.1, 0.0, 0.1)
    )

    with pytest.raises(ValueError, match="initial_strain"):
        run_locally(maker.make(si_structure), raise_immediately=True)


@pytest.fixture(scope="module")
def mock_avg_vol_db(test_dir):
    pytest.MonkeyPatch().setattr(
        atomate2.common.jobs.mpmorph,
        "_DEFAULT_AVG_VOL_FILE",
        test_dir / "common/avg_vol_subset_for_test.json.bz2",
    )


def test_get_ref_file(mock_avg_vol_db):
    assert isinstance(_get_average_volumes_file(), DataFrame)


def test_download_ref_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        atomate2.common.jobs.mpmorph,
        "_DEFAULT_AVG_VOL_FILE",
        tmp_path / "db_avg_vols.json.gz",
    )
    avg_vols = _get_average_volumes_file()
    assert isinstance(avg_vols, DataFrame)
    assert len(avg_vols) > 0


@pytest.mark.parametrize(
    "db, ignore_oxi_states", [("icsd", [True, False]), ("mp", [True])]
)
def test_get_average_volume_from_icsd(
    db: str, ignore_oxi_states: list[bool], mock_avg_vol_db
):
    comp = Composition({"Ag+": 1, "Cl5+": 1, "O2-": 3})

    avg_vols = _get_average_volumes_file()
    avg_vols = avg_vols[avg_vols["source"] == db]

    kwargs = {}
    if db == "icsd":
        ref_vols = {0: 14.204405661000004, 1: 14.244954961061925}
        get_avg_vol_func = get_average_volume_from_db_cached
        args = (db,)
    elif db == "mp":
        ref_vols = {1: 17.845894151307604}
        get_avg_vol_func = get_average_volume_from_mp
        args = tuple()
    else:
        raise ValueError(f"Unknown database {db}")

    for ignore_oxi in ignore_oxi_states:
        chem_env = "Ag__Cl__O" if ignore_oxi else "Ag+__Cl5+__O2-"

        kwargs = {"ignore_oxi_states": ignore_oxi} if db == "icsd" else {}
        assert (
            _get_chem_env_key_from_composition(comp, ignore_oxi_states=ignore_oxi)
            == chem_env
        )
        assert (
            len(
                avg_vols[
                    (avg_vols["chem_env"] == chem_env)
                    & (~avg_vols["with_oxi"] if ignore_oxi else avg_vols["with_oxi"])
                ]
            )
            > 0
        )

        assert get_avg_vol_func(comp, *args, **kwargs) == pytest.approx(
            ref_vols[ignore_oxi]
        )

    comp = Composition({"Ag+": 1, "Cu2+": 1, "Cl-": 3})
    if db == "icsd":
        ref_vols = {0: 19.471460609572503, 1: 18.989196360342223}
    elif db == "mp":
        ref_vols = {1: 21.972236147327344}

    for ignore_oxi in ignore_oxi_states:
        chem_env = "Ag__Cl__Cu" if ignore_oxi else "Ag+__Cl-__Cu2+"
        kwargs = {"ignore_oxi_states": ignore_oxi} if db == "icsd" else {}
        assert (
            _get_chem_env_key_from_composition(comp, ignore_oxi_states=ignore_oxi)
            == chem_env
        )
        assert get_avg_vol_func(comp, *args, **kwargs) == pytest.approx(
            ref_vols[ignore_oxi]
        )

    # test value error on missing data for elements
    with pytest.raises(ValueError, match="No unary"):
        get_avg_vol_func(Composition({"Og2+": 1}), *args, **kwargs)

    # test that there's a fallback for when the only available data is unary
    assert len(avg_vols[avg_vols["chem_env"] == "Ag__Os"]) == 0
    assert get_avg_vol_func(Composition("Ag Os"), *args, **kwargs) == pytest.approx(
        15.299831934654062 if db == "icsd" else 21.993489561622383
    )


@pytest.mark.skipif(
    which("packmol") is None, reason="packmol must be installed to run this test."
)
def test_get_random_packed_structure(test_dir, mock_avg_vol_db):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher()

    comp = Composition({"Mg2+": 6, "Si4+": 3, "O2-": 12})

    kwargs = {
        "composition": comp,
        "target_atoms": 64,
        "vol_per_atom_source": "icsd",
        "packmol_seed": 123456,
    }
    random_struct_1 = get_random_packed_structure(**kwargs)

    random_struct_job = get_random_packed_structure(**kwargs, return_as_job=True)
    response = run_locally(random_struct_job)
    random_struct_2 = response[random_struct_job.uuid][1].output

    assert matcher.fit(random_struct_1, random_struct_2)
