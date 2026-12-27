import numpy as np
import pytest
from ase.calculators.emt import EMT
from pymatgen.core import Lattice, Structure

from atomate2.common.jobs.phonons import (
    generate_frequencies_eigenvectors,
    generate_phonon_displacements,
)
from atomate2.common.jobs.qha import calc_thermo_data


def test_calc_thermo_data(tmp_dir):
    """Both kinds of phonon documents give the same values per formula unit."""
    # hcp Cu with 4 formula units in the unit cell and 2 in the primitive cell
    structure = Structure.from_spacegroup(
        "P6_3/mmc", Lattice.hexagonal(2.55, 4.17), ["Cu"], [[1 / 3, 2 / 3, 1 / 4]]
    ) * [1, 1, 2]
    kwargs = {
        "structure": structure,
        "supercell_matrix": np.eye(3) * 2,
        "displacement": 0.01,
        "sym_reduce": True,
        "symprec": 1e-3,
        "use_symmetrized_structure": None,
        "kpath_scheme": "seekpath",
        "code": "vasp",
    }
    supercells = generate_phonon_displacements.original(**kwargs)
    forces = [cell.to_ase_atoms(calculator=EMT()).get_forces() for cell in supercells]
    ids = ["1"] * len(forces)
    run_info = {
        f"{run}_run_{key}": None
        for run in ("static", "born", "optimization")
        for key in ("job_dir", "uuid")
    }
    atomate2_doc, emmet_doc = (
        generate_frequencies_eigenvectors.original(
            displacement_data={"forces": forces, "uuids": ids, "dirs": ids},
            total_dft_energy=-4.0,
            store_force_constants=False,
            phonon_doc_schema=schema,
            **kwargs,
            **run_info,
        )
        for schema in ("atomate2", "emmet")
    )
    # the documents of the pheasy and hiPhive workflows have no volume
    emmet_doc.volume_per_formula_unit = None

    atomate2_data, emmet_data = calc_thermo_data.original([atomate2_doc, emmet_doc])
    assert emmet_data.total_dft_energy == pytest.approx(-1)
    assert emmet_data.volume_per_formula_unit == pytest.approx(structure.volume / 4)
    assert atomate2_data.temperatures[30] == emmet_data.temperatures[30] == 300
    # emmet integrates the phonon DOS, and atomate2 sums over the q-point mesh
    for key in ("free_energies", "entropies", "heat_capacities", "internal_energies"):
        value, expected = getattr(emmet_data, key)[30], getattr(atomate2_data, key)[30]
        assert value == pytest.approx(expected, rel=0.05), key
