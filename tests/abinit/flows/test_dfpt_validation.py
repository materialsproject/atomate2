import pytest

from atomate2.abinit.flows.dfpt_base import DfptFlowMaker
from atomate2.abinit.flows.dfpt_core import PhononMaker


def test_dfpt_flow_requires_a_perturbation_maker():
    with pytest.raises(ValueError, match="At least one of dde_maker, phonon_maker"):
        DfptFlowMaker()


def test_phonon_maker_runs_base_validation():
    PhononMaker()  # defaults are valid
    PhononMaker(with_dde=False)  # DDK and DDE disabled together
    with pytest.raises(ValueError, match="DDK calculations are required"):
        PhononMaker(ddk_maker=None)
    with pytest.raises(ValueError, match="one of ngqpt, qpt_list"):
        PhononMaker(ngqpt=[2, 2, 2], qpt_list=[[0, 0, 0]])


def test_phonon_maker_without_dde_disables_dipdip():
    from atomate2.abinit.jobs.anaddb import AnaddbPhBandsDOSMaker
    from atomate2.abinit.sets.anaddb import AnaddbPhbandsDOSInputGenerator

    def settings(maker):
        return maker.anaddb_maker.input_set_generator.user_abinit_settings

    assert "dipdip" not in settings(PhononMaker())
    assert settings(PhononMaker(with_dde=False))["dipdip"] == 0

    # a dipdip set by the user is kept, and the user's maker is not changed
    anaddb_maker = AnaddbPhBandsDOSMaker(
        input_set_generator=AnaddbPhbandsDOSInputGenerator(
            user_abinit_settings={"dipdip": 1}
        )
    )
    assert settings(PhononMaker(with_dde=False, anaddb_maker=anaddb_maker)) == {
        "dipdip": 1
    }
    anaddb_maker = AnaddbPhBandsDOSMaker()
    PhononMaker(with_dde=False, anaddb_maker=anaddb_maker)
    assert anaddb_maker.input_set_generator.user_abinit_settings == {}
