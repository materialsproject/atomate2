import logging
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from unittest import mock

import pytest
from jobflow import JobStore
from jobflow.settings import JobflowSettings
from maggma.stores import MemoryStore
from monty.serialization import loadfn
from pymatgen.core import Structure

from atomate2.utils.log import initialize_logger


@pytest.fixture(scope="session")
def test_dir():
    module_dir = Path(__file__).resolve().parent
    test_dir = module_dir / "test_data"
    return test_dir.resolve()


@pytest.fixture(scope="session")
def compile_nequip(test_dir, tmp_path_factory):
    """Compile the NequIP test model for "ase" or "batch" (torch-sim), once each."""

    @cache
    def _compile(target):
        package = test_dir / "forcefields" / "nequip" / "sr_ti_o3.nequip.zip"
        compiled = tmp_path_factory.mktemp("nequip") / f"{target}.nequip.pt2"
        options = ["--mode", "aotinductor", "--device", "cpu", "--target", target]
        command = [sys.executable, "-m", "nequip.scripts.compile"]
        subprocess.run([*command, package, compiled, *options], check=True)
        return compiled

    return _compile


@pytest.fixture(scope="session")
def log_to_stdout():
    # Set Logging
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    ch.setFormatter(formatter)
    root.addHandler(ch)


@pytest.fixture(scope="session")
def clean_dir(debug_mode):
    old_cwd = os.getcwd()
    new_path = tempfile.mkdtemp()
    os.chdir(new_path)
    yield
    if debug_mode:
        initialize_logger().log(f"Tests ran in {new_path}")
    else:
        os.chdir(old_cwd)
        shutil.rmtree(new_path)


@pytest.fixture(autouse=True)
def tmp_dir():
    """Same as clean_dir but is fresh for every test"""

    old_cwd = os.getcwd()
    new_path = tempfile.mkdtemp()
    os.chdir(new_path)
    yield
    os.chdir(old_cwd)
    shutil.rmtree(new_path)


@pytest.fixture(scope="session")
def debug_mode():
    return False


@pytest.fixture(scope="session")
def lpad(database, debug_mode):
    try:
        from fireworks import LaunchPad
    except ImportError as exc:
        raise ImportError(
            "Please pip install fireworks to use this test fixture."
        ) from exc
    lpad = LaunchPad(name=database)
    lpad.reset("", require_password=False)
    yield lpad

    if not debug_mode:
        lpad.reset("", require_password=False)
        for coll in lpad.db.list_collection_names():
            lpad.db[coll].drop()


@pytest.fixture
def memory_jobstore():
    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    store.connect()

    return store


@pytest.fixture(scope="session", autouse=True)
def log_to_stdout_auto_use():
    initialize_logger()


@pytest.fixture
def si_structure(test_dir):
    return Structure.from_file(test_dir / "structures" / "Si.cif")


@pytest.fixture
def si_diamond(test_dir):
    return Structure.from_file(test_dir / "structures" / "Si_diamond.cif")


@pytest.fixture
def al2_au_structure(test_dir):
    return Structure.from_file(test_dir / "structures" / "Al2Au.cif")


@pytest.fixture
def sr_ti_o3_structure(test_dir):
    return Structure.from_file(test_dir / "structures" / "SrTiO3.cif")


@pytest.fixture
def ba_ti_o3_structure(test_dir):
    return Structure.from_file(test_dir / "structures" / "BaTiO3.cif")


@pytest.fixture(autouse=True)
def mock_jobflow_settings(memory_jobstore):
    """Mock the jobflow settings to use our specific jobstore (with data store)."""

    settings = JobflowSettings(JOB_STORE=memory_jobstore)

    with mock.patch("jobflow.SETTINGS", settings):
        yield


@pytest.fixture(
    params=[
        "Si_227",
        "Fe_229",
        "S_58",
        "Rb2P3_69",
        "K2Au3_71",
        "LaI3_63",
        "KCeF4_123",
        "RbO2_129",
        "BaN2_15",
        "TiNi_11",
        "CaC2_2",
        "KNO3_160",
        "ZnO_186",
    ],
    ids=[
        "F cubic",
        "I cubic",
        "P orth",
        "I orth",
        "F orth",
        "C orth",
        "P tet",
        "I tet",
        "C mono",
        "P mono",
        "tri",
        "rhom",
        "hex",
    ],
    scope="session",
)
def symmetry_structure(test_dir, request):
    """The structures are copied from amset.
    See https://github.com/hackingmaterials/amset/blob/main/tests/conftest.py
    """
    return loadfn(test_dir / "symmetry_structures" / f"{request.param}.json.gz")


def pytest_addoption(parser):
    parser.addoption(
        "--abinit-integration",
        action="store_true",
        default=False,
        help="Run abinit integration tests. "
        "This basically runs the same tests but without the mocking.",
    )
