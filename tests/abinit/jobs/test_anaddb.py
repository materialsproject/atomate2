import logging
from types import SimpleNamespace

import pytest
from abipy.abio.inputs import AnaddbInput
from monty.serialization import dumpfn

from atomate2.abinit.jobs.anaddb import _warn_if_becs_missing, anaddb_input_needs_becs


@pytest.mark.parametrize(
    ("anaddb_vars", "needs_becs"),
    [
        ({}, False),  # anaddb defaults: no IFCs, no dielectric tensor
        ({"ifcflag": 1}, True),  # dipdip defaults to 1
        ({"ifcflag": 1, "dipdip": 0}, False),
        ({"ifcflag": 1, "dipdip": -1}, True),
        ({"dieflag": 1}, True),
        ({"dieflag": 2}, False),  # electronic dielectric tensor only
        ({"dieflag": 3}, True),
        ({"nlflag": 3, "dieflag": 0}, False),  # SHG
    ],
)
def test_anaddb_input_needs_becs(anaddb_vars, needs_becs):
    assert anaddb_input_needs_becs(anaddb_vars) is needs_becs


@pytest.mark.parametrize(
    ("anaddb_vars", "born", "warns"),
    [
        ({"ifcflag": 1, "dipdip": 1}, None, True),
        ({"ifcflag": 1, "dipdip": 1}, [[[0.0] * 3] * 3], False),  # computed
        ({"ifcflag": 1, "dipdip": 0}, None, False),  # not needed
    ],
)
def test_warn_if_becs_missing(tmp_path, si_structure, caplog, anaddb_vars, born, warns):
    anaddb_input = AnaddbInput(si_structure)
    anaddb_input.set_vars(anaddb_vars)
    dumpfn(anaddb_input, tmp_path / "anaddb_input.json")
    task_doc = SimpleNamespace(output=SimpleNamespace(born=born))

    with caplog.at_level(logging.WARNING, logger="atomate2.abinit.jobs.anaddb"):
        _warn_if_becs_missing(task_doc, tmp_path)
    assert ("Born effective charges" in caplog.text) is warns
