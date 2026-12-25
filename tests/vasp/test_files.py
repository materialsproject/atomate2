import gzip
from pathlib import Path

import pytest

from atomate2.vasp.files import copy_vasp_outputs, get_largest_relax_extension


@pytest.mark.parametrize(
    "copy_kwargs,files",
    [
        ({}, ("POSCAR", "INCAR", "OUTCAR", "vasprun.xml")),
        ({"contcar_to_poscar": False}, ("CONTCAR", "INCAR")),
        ({"additional_vasp_files": ("CHGCAR",)}, ("POSCAR", "INCAR", "CHGCAR")),
    ],
)
def test_copy_vasp_outputs_static(vasp_test_dir, tmp_dir, copy_kwargs, files):
    path = vasp_test_dir / "Si_band_structure" / "static" / "outputs"
    copy_vasp_outputs(src_dir=path, **copy_kwargs)

    for file in files:
        assert Path(file).exists()


@pytest.mark.parametrize(
    "copy_kwargs,files",
    [
        ({}, ("POSCAR", "INCAR", "KPOINTS", "OUTCAR", "vasprun.xml")),
        ({"contcar_to_poscar": False}, ("CONTCAR", "INCAR", "KPOINTS")),
        ({"additional_vasp_files": ("vasp.out",)}, ("POSCAR", "INCAR", "vasp.out")),
    ],
)
def test_copy_vasp_outputs_double(vasp_test_dir, tmp_dir, copy_kwargs, files):
    path = vasp_test_dir / "Si_old_double_relax" / "outputs"
    copy_vasp_outputs(src_dir=path, **copy_kwargs)

    for file in files:
        assert Path(file).exists()


def test_get_largest_relax_extension(vasp_test_dir):
    path = vasp_test_dir / "Si_old_double_relax" / "outputs"
    extension = get_largest_relax_extension(directory=path)
    assert extension == ".relax2"

    path = vasp_test_dir / "Si_band_structure" / "static" / "outputs"
    extension = get_largest_relax_extension(directory=path)
    assert extension == ""


def _make_prev_dir(names):
    """Create a fake, gzipped previous calculation directory."""
    prev_dir = Path("prev")
    prev_dir.mkdir()
    for name in ("INCAR", "OUTCAR", "CONTCAR", "vasprun.xml", "POTCAR", *names):
        with gzip.open(prev_dir / f"{name}.gz", "wt") as file:
            file.write(name)
    return prev_dir


@pytest.mark.parametrize("additional", [("CHGCAR",), ("CHGCAR", "TAUCAR")])
def test_copy_vasp_outputs_taucar(tmp_dir, additional):
    prev_dir = _make_prev_dir(["CHGCAR", "TAUCAR"])
    copy_vasp_outputs(src_dir=prev_dir, additional_vasp_files=additional)

    assert Path("CHGCAR").read_text() == "CHGCAR"
    assert Path("TAUCAR").read_text() == "TAUCAR"


def test_copy_vasp_outputs_taucar_only_with_chgcar(tmp_dir):
    prev_dir = _make_prev_dir(["WAVECAR", "TAUCAR"])
    copy_vasp_outputs(src_dir=prev_dir, additional_vasp_files=("WAVECAR",))

    assert not list(Path().glob("TAUCAR*"))


def test_copy_vasp_outputs_missing_taucar(tmp_dir):
    prev_dir = _make_prev_dir(["CHGCAR"])

    # explicitly requested: must exist
    with pytest.raises(FileNotFoundError, match="TAUCAR"):
        copy_vasp_outputs(src_dir=prev_dir, additional_vasp_files=("TAUCAR",))

    # implied by CHGCAR: optional
    copy_vasp_outputs(src_dir=prev_dir, additional_vasp_files=("CHGCAR",))
    assert Path("CHGCAR").exists()
    assert not list(Path().glob("TAUCAR*"))


@pytest.mark.parametrize(
    "taucars,expected",
    [
        # custodian leaves the TAUCAR of the last relaxation without an extension
        (["TAUCAR"], "TAUCAR"),
        # a suffixed file takes precedence if present
        (["TAUCAR", "TAUCAR.relax2"], "TAUCAR.relax2"),
    ],
)
def test_copy_vasp_outputs_double_relax_taucar(tmp_dir, taucars, expected):
    names = [
        f"{name}.relax{idx}"
        for name in ("INCAR", "OUTCAR", "CONTCAR", "vasprun.xml", "CHGCAR")
        for idx in (1, 2)
    ]
    prev_dir = _make_prev_dir(names + taucars)
    copy_vasp_outputs(src_dir=prev_dir, additional_vasp_files=("CHGCAR",))

    assert Path("CHGCAR").read_text() == "CHGCAR.relax2"
    assert Path("TAUCAR").read_text() == expected
