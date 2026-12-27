"""Write training data, 40 distorted cells of SrTiO3 with springs between neighbors."""

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.neighborlist import neighbor_list
from pymatgen.core import Structure

ideal = Structure.from_file("../../structures/SrTiO3.cif").to_ase_atoms()
rng = np.random.default_rng(1)
cells = []
for _ in range(40):
    atoms = ideal.copy()
    atoms.info.clear()
    strain = 0.01 * rng.uniform(-1, 1, (3, 3))
    atoms.set_cell(atoms.cell @ (np.eye(3) + strain + strain.T), scale_atoms=True)
    atoms.rattle(0.05, rng=rng)
    # the neighbors, image cells, and equilibrium distances of the ideal cell
    i, j, shift, length = neighbor_list("ijSd", ideal, 3.5)
    vectors = atoms.positions[j] - atoms.positions[i] + shift @ atoms.cell
    distances = np.linalg.norm(vectors, axis=1)
    pull = 5 * (distances - length)  # 5 eV/A^2
    pair_forces = (pull / distances)[:, None] * vectors
    forces = np.zeros((5, 3))
    np.add.at(forces, i, pair_forces)
    # neighbor_list has every pair twice, so energy and stress get a factor of 1/2
    energy = -40 + 0.25 * np.sum(pull * (distances - length))
    stress = 0.5 * vectors.T @ pair_forces / atoms.get_volume()
    atoms.calc = SinglePointCalculator(
        atoms, energy=energy, forces=forces, stress=stress
    )
    cells.append(atoms)
write("sr_ti_o3.xyz", cells)
