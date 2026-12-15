from atomate2.aims.jobs.core import BandStructureMaker


def test_band_structure_maker_parses_band_structure():
    assert BandStructureMaker().task_document_kwargs == {"parse_bandstructure": "line"}

    maker = BandStructureMaker(task_document_kwargs={"parse_bandstructure": False})
    assert maker.task_document_kwargs == {"parse_bandstructure": False}
