import pytest
from jobflow import run_locally
from pymatgen.core.structure import Structure

from atomate2.vasp.flows.phonons import PhononMaker
from atomate2.vasp.flows.qha import QhaMaker
from atomate2.vasp.powerups import (
    update_user_incar_settings,
    update_user_kpoints_settings,
)


def test_qha(mock_vasp, clean_dir, si_diamond: Structure):
    # mapping from job name to directory containing test files
    ref_paths = {
        "EOS equilibrium relaxation": "Si_qha/EOS_equilibrum_relaxation",
        "phonon static 1/1 eos deformation 1": "Si_qha/static_1_1",
        "static eos deformation 1": "Si_qha/static_eos_deformation_1",
    }

    # automatically use fake VASP and write POTCAR.spec during the test
    mock_vasp(ref_paths)

    qha_maker = QhaMaker(
        number_of_frames=0,
        phonon_maker=PhononMaker(born_maker=None, bulk_relax_maker=None),
        ignore_imaginary_modes=True,
        skip_analysis=True,
        min_length=8,
    ).make(structure=si_diamond)

    qha_maker = update_user_incar_settings(qha_maker, {"NPAR": 4, "ISMEAR": 0})
    qha_maker = update_user_kpoints_settings(
        qha_maker, kpoints_updates={"reciprocal_density": 10}
    )

    # run the flow or job and ensure that it finished running successfully
    responses = run_locally(qha_maker, create_folders=True, ensure_success=True)
    assert len(responses) == 10


def test_qha_default_eos_relax(mock_vasp, clean_dir, si_diamond: Structure):
    # reference relaxations at the equilibrium volume and at -5 % linear strain
    ref_paths = {
        "EOS equilibrium relaxation": "Si_qha_2/tight_relax_1",
        "tight relax deformation 0": "Si_qha_2/tight_relax_1_d0",
    }
    fake_run_vasp_kwargs = {
        "incar_settings": ["NSW", "ENCUT", "EDIFF", "EDIFFG", "LWAVE"],
        "check_inputs": ["incar", "poscar", "potcar"],
    }
    mock_vasp(ref_paths, dict.fromkeys(ref_paths, fake_run_vasp_kwargs))

    # run only the relaxations, which are the first flow of the workflow
    eos_flow = QhaMaker(number_of_frames=1).make(structure=si_diamond).jobs[0]
    # the volume of the strained cell stays fixed
    eos_set = eos_flow.jobs[1].maker.input_set_generator
    assert eos_set.get_input_set(si_diamond, potcar_spec=True).incar["ISIF"] == 2
    responses = run_locally(eos_flow, create_folders=True, ensure_success=True)

    equilibrium, strained = (
        responses[job.uuid][1].output.output for job in eos_flow.jobs[:2]
    )
    assert equilibrium.energy == pytest.approx(-43.40054)
    assert strained.energy == pytest.approx(-42.19531)
    assert strained.structure.volume == pytest.approx(
        0.95**3 * equilibrium.structure.volume
    )
