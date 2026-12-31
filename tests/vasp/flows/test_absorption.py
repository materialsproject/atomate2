import pytest
from emmet.core.tasks import TaskDoc
from jobflow import run_locally
from pymatgen.core import Structure

from atomate2.vasp.flows.absorption import MPAbsorptionMaker


def test_absorption_flow_structure(vasp_test_dir):
    structure = Structure.from_file(
        f"{vasp_test_dir}/GaAs_absorption/pbesol_pre_relax/inputs/POSCAR.gz"
    )

    flow = MPAbsorptionMaker().make(structure)
    assert [job.name for job in flow.jobs] == [
        "MP meta-GGA double relax",
        "static",
        "IPA maker",
        "RPA maker",
    ]

    flow = MPAbsorptionMaker(relax_maker=None).make(structure)
    assert [job.name for job in flow.jobs] == ["static", "IPA maker", "RPA maker"]


def test_absorption_flow(mock_vasp, clean_dir, vasp_test_dir):
    ref_paths = {
        "MP pre-relax 1": "GaAs_absorption/pbesol_pre_relax",
        "MP meta-GGA relax 2": "GaAs_absorption/r2scan_relax",
        "static": "GaAs_absorption/static",
        "IPA maker": "GaAs_absorption/ipa",
        "RPA maker": "GaAs_absorption/rpa",
    }
    # NCORE and KPAR are cluster-specific run settings
    run_settings = {"incar_exclude": ["NCORE", "KPAR"]}
    fake_run_vasp_kwargs = {
        "MP pre-relax 1": {
            "incar_settings": ["GGA", "ENCUT", "ISIF", "NSW"],
            **run_settings,
        },
        "MP meta-GGA relax 2": {
            "incar_settings": ["METAGGA", "ENCUT", "ISIF", "NSW"],
            **run_settings,
        },
        "static": {
            "incar_settings": ["GGA", "ENCUT", "ENAUG", "NSW", "ISMEAR", "LWAVE"],
            **run_settings,
        },
        "IPA maker": {
            "incar_settings": ["ALGO", "LOPTICS", "CSHIFT", "NBANDS", "NEDOS"],
            **run_settings,
        },
        "RPA maker": {
            "incar_settings": ["ALGO", "NELM", "NOMEGA", "NBANDS", "NKREDX"],
            **run_settings,
        },
    }
    structure = Structure.from_file(
        f"{vasp_test_dir}/GaAs_absorption/pbesol_pre_relax/inputs/POSCAR.gz"
    )

    mock_vasp(ref_paths, fake_run_vasp_kwargs)

    flow = MPAbsorptionMaker().make(structure)
    responses = run_locally(flow, create_folders=True, ensure_success=True)

    ipa_doc = responses[flow.jobs[2].uuid][1].output
    assert isinstance(ipa_doc, TaskDoc)
    assert ipa_doc.calcs_reversed[0].input.incar["LOPTICS"] is True
    assert ipa_doc.output.bandgap == pytest.approx(0.4516, abs=1e-3)

    rpa_doc = responses[flow.jobs[3].uuid][1].output
    assert isinstance(rpa_doc, TaskDoc)
    assert rpa_doc.calcs_reversed[0].input.incar["ALGO"].lower() == "chi"
