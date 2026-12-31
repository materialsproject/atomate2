(codes.forcefields)=

# Machine Learning forcefields / interatomic potentials

`atomate2` includes an interface to many common machine learning interatomic potentials (MLIPs), also known as machine learning forcefields (MLFFs), or foundation potentials (FPs) for universal variants.

## Installation

No forcefield is installed together with `atomate2`.
First, `atomate2` is installed with the `ase` extra, and then the package of each forcefield to be used is installed separately.
The package names are listed in the table below. For example, for MACE:

```
pip install 'atomate2[ase]'
pip install mace-torch
```

To try out the forcefield jobs and workflows before a forcefield is chosen, the `forcefields-demo` extra can be installed instead, which includes CHGNet:

```
pip install 'atomate2[forcefields-demo]'
```

Most forcefield packages are built on PyTorch, and the supported PyTorch versions differ between packages.
When a new forcefield is installed into an existing environment, the installed PyTorch version may be changed, and other forcefields may stop working.
Therefore, the PyTorch requirements should be checked before a forcefield is installed. If in doubt, a separate environment should be used.
The package versions that are tested together are listed in the `strict-forcefields-*` groups in [pyproject.toml](https://github.com/materialsproject/atomate2/blob/main/pyproject.toml).

Every forcefield job, whether a relaxation, a static calculation, a molecular dynamics run or an NEB calculation, is set up with the same parameters (defined in `atomate2.forcefields.utils.ForceFieldMixin`):

- `force_field_name`: the name of the forcefield, for example `"MACE_MP_0"` or `"MACE-MP-0"`. The table below lists all names you can use.
- `calculator_meta`: use this instead of `force_field_name` if your forcefield is not in the table. See [Using custom calculators](#custom-calculators) below.
- `calculator_kwargs`: settings for the calculator, for example the model to load. Many forcefields in the table come with default settings. Any setting you give here takes precedence.
- `task_document_kwargs`: extra settings for the output document. For relaxations and static calculations, please use `ionic_step_data` and `store_trajectory` instead, as this parameter is deprecated there.

## Using predefined forcefields supported via `atomate2.forcefields.utils.MLFF`

Support is provided for the following models, which can be selected using `atomate2.forcefields.utils.MLFF`, as shown in the table below (in alphabetical order):
**You need only install packages for the forcefields you wish to use.**

| Forcefield Name | `MLFF` | Reference | Description |
| ---- | ---- | ---- | ---- |
| Allegro | `Allegro` | [10.1038/s41467-023-36329-y](https://doi.org/10.1038/s41467-023-36329-y) | Requires the `nequip-allegro` package |
| CHGNet | `CHGNet` | [10.1038/s42256-023-00716-3](https://doi.org/10.1038/s42256-023-00716-3) | Available via the `chgnet` and `matgl` packages |
| DeepMD | `DeepMD` | [10.1103/PhysRevB.108.L180104](https://doi.org/10.1103/PhysRevB.108.L180104) | The Deep Potential model used for this test is `UniPero`, a universal interatomic potential for perovskite oxides. It can be downloaded [here](https://github.com/sliutheorygroup/UniPero) |
| FAIRChem | `FAIRChem` | [Meta's FAIRChem Github](https://github.com/facebookresearch/fairchem) | Proprietary, requires extra authentication. [See notes below.](#fairchem-notes) |
| Gaussian Approximation Potential (GAP) | `GAP` | [10.1103/PhysRevLett.104.136403](https://doi.org/10.1103/PhysRevLett.104.136403) |  Relies on `quippy-ase` package |
| M3GNet | `M3GNet` | [10.1038/s43588-022-00349-3](https://doi.org/10.1038/s43588-022-00349-3) | Relies on `matgl` package |
| MACE-Field | `MACE_FIELD` | [10.1103/b116-xy8k](https://doi.org/10.1103/b116-xy8k) | Born effective charges and dielectric tensor only, via `ForceFieldDielectricMaker`. Relies on the MACE-Field fork of `mace_torch` and a model file. [See notes below.](#mace-field-notes) |
| MACE-MP-0 | `MACE` or `MACE_MP_0` (recommended) | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Relies on `mace_torch` and optionally `torch_dftd` packages |
| MACE-MP-0b3 | `MACE_MP_0B3` | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Relies on `mace_torch` and optionally `torch_dftd` packages |
| MACE-MPA-0 | `MACE_MPA_0` | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Relies on `mace_torch` and optionally `torch_dftd` packages |
| MatPES-PBE | `MATPES_PBE` | [10.48550/arXiv.2503.04070](https://doi.org/10.48550/arXiv.2503.04070) | Relies on `matgl`. Defaults to TensorNet architecture, but can also use M3GNet or CHGNet architectures via kwargs. See `atomate2.forcefields.utils._DEFAULT_CALCULATOR_KWARGS` for more options. |
| MatPES-r<sup>2</sup>SCAN | `MATPES_R2SCAN`| [10.48550/arXiv.2503.04070](https://doi.org/10.48550/arXiv.2503.04070) | Relies on `matgl`. Defaults to TensorNet architecture, but can also use M3GNet or CHGNet architectures via kwargs. See `atomate2.forcefields.utils._DEFAULT_CALCULATOR_KWARGS` for more options. |
| MatterSim | `MatterSim` | [arXiv:2405.04967](https://arxiv.org/abs/2405.04967) | Requires the `mattersim` package |
| Neuroevolution Potential (NEP) | `NEP` | [10.1103/PhysRevB.104.104309](https://doi.org/10.1103/PhysRevB.104.104309) | Relies on `calorine` package |
| Neural Equivariant Interatomic Potentials (Nequip) | `Nequip` | [10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5) | Relies on the `nequip` package |
| SevenNet | `SevenNet` | [10.1021/acs.jctc.4c00190](https://doi.org/10.1021/acs.jctc.4c00190) | Relies on the `sevenn` package |
| Universal Point Edge Transformer (UPET) | `UPET` | [10.1038/s41467-025-65662-7](https://doi.org/10.1038/s41467-025-65662-7) | Relies on the `upet` package. Defaults to the "pet-mad-s" model. |

## Using custom calculators {#custom-calculators}

If your forcefield is not in the table above, you can still use it, provided it has an ASE calculator.
In this case, set `calculator_meta` instead of `force_field_name`, and give the location of the calculator in one of two ways:

- as an import path written as a string, e.g. `"chgnet.model.dynamics.CHGNetCalculator"`;
- as a dictionary with the module and the name, e.g. `{"@module": "chgnet.model.dynamics", "@callable": "CHGNetCalculator"}`.

Both examples below set up a static calculation with the CHGNet calculator:

```python
from pymatgen.core import Lattice, Structure

from atomate2.forcefields.jobs import ForceFieldStaticMaker

structure = Structure.from_spacegroup(
    "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
).get_primitive_structure()

# import string
job = ForceFieldStaticMaker(
    calculator_meta="chgnet.model.dynamics.CHGNetCalculator",
).make(structure)

# monty-style dictionary
job = ForceFieldStaticMaker(
    calculator_meta={
        "@module": "chgnet.model.dynamics",
        "@callable": "CHGNetCalculator",
    },
).make(structure)
```

Instead of a calculator class, you can also give a function that creates a calculator.
For example, the MACE foundation models are usually loaded with the `mace_mp` function from the `mace-torch` package:

```python
job = ForceFieldStaticMaker(
    calculator_meta="mace.calculators.mace_mp",
    calculator_kwargs={"model": "medium-omat-0"},
).make(structure)
```

Put any settings for the calculator in `calculator_kwargs`, as in the MACE example.
Please do not pass a calculator object that you have already created: the job settings have to be saved to a file or database, which is not possible for such an object.

### Things to keep in mind

Do not set `force_field_name` together with `calculator_meta`.
If you do, the default settings of that forcefield are passed to your calculator as well, and it may fail because of them.
For example, with `force_field_name="CHGNet"`, your calculator would also receive `stress_unit="eV/A3"`.

Setting `default_dtype` has no effect for custom calculators at the moment, even if the calculator itself has a parameter with this name, like `mace_mp`.
You will not get a warning about this.
Currently, `default_dtype` only works with the MACE and matgl models from the table.

In the output document, you will find the name of the class or function you used as the forcefield name, for example `CHGNetCalculator` or `mace_mp`.
The package version is stored as well, if it can be found.
It may be missing if the package is installed under a different name than the one used for importing it, for example `mace-torch` and `mace`.

The `from_force_field_name` shortcut of the workflows does not support custom calculators.
To run a whole workflow, such as a phonon calculation, with a custom calculator, set up each job maker with `calculator_meta` yourself and pass these makers to the workflow.

In older versions of `atomate2`, the dictionary was given as `force_field_name`.
You can still do this, but it may stop working in a future version, so please switch to `calculator_meta`.

## CALPHAD workflow {#calphad}

`CalphadMaker` fits a CALPHAD database for a binary system with a force field.
It uses the `sqs2tdb` tool of [ATAT](https://axelvandewalle.github.io/www-avdw/atat/) ([van de Walle et al., 2017](https://doi.org/10.1016/j.calphad.2017.05.005)).
The [CALPHAD tutorial](https://github.com/materialsproject/atomate2/blob/main/tutorials/calphad_workflow.ipynb) runs it for Ni-Re, Co-Ni and Cr-V with four force fields.

```{warning}
This workflow is new and has not been tested widely.
It might still change in future versions.
```

The workflow needs the `phonons` extra, `pip install 'atomate2[phonons]'`.
ATAT is not a Python package, so install it yourself.
`make` and `make install` in the ATAT folder build all of ATAT, copy it to `~/bin` and write the `~/.atat.rc` file that `sqs2tdb` reads.
This workflow only needs three of the ATAT programs, which build in a few seconds:

```bash
curl -sSLO https://axelvandewalle.github.io/www-avdw/atat/atat3_52.tar.gz
tar xzf atat3_52.tar.gz
make -C atat/src cellcvrt nntouch lsfit
echo "set atatdir=$PWD/atat" > ~/.atat.rc
export PATH=$PWD/atat/src:$PATH
```

`sqs2tdb` calls the other ATAT programs by name, so the ATAT `src` folder must be on your `PATH`.
`SQS2TDB_CMD` in the atomate2 settings only sets how `sqs2tdb` itself is called.
The workflow also runs `cellcvrt` and reads `atatdir` itself, so both must work in the Python process that runs the jobs.

The special quasirandom structures (SQS) of each lattice come from the ATAT database.
The default lattices are FCC_A1, HCP_A3 and LIQUID.
Each solid SQS is relaxed with FIRE, including the cell, to `fmax=0.01` eV/Å in at most 1000 steps.
Each liquid SQS is repeated three times along each lattice vector, which gives 864 atoms for the 32-atom SQS of the database.
With 256 atoms, the liquid mixing energy of Ni-Re with MACE-OMAT-0-medium differed by 2 kJ/mol from that with 864 atoms.
It is melted for 10 ps at `melt_temperature`.
It is then run for 20 ps at `liquid_temperature`, and the first 5 ps are left out of the mean potential energy.
Both liquid runs are isotropic NPT at zero pressure, with no net momentum.
The mean squared displacement leaves out the motion of the centre of mass.
The phonons of each relaxed solid SQS give its harmonic vibrational entropy.
For them the atoms are relaxed again at fixed cell to `fmax=0.001` eV/Å.
The displacements are run in a diagonal supercell with all lattice vectors at least 20 Å long.
The entropy is phonopy's sum over a q-point mesh at 3000 K.
At this temperature the excess entropy of an SQS is close to its high temperature limit, which `sqs2tdb` expects.
In our tests it changed by at most 0.014 k_B/atom between supercells of 20 and 25 Å.
Finally, `sqs2tdb` fits the energies and vibrational entropies of each lattice and writes one TDB file.
The vibrational entropy adds a term linear in T to the mixing terms of the solids.
Set `phonon_maker=None` to fit the energies only.
Set `short_range_order=True` to add the low-order CVM approximation of the short range order of `sqs2tdb -fit -sro`.
It applies to FCC_A1, BCC_A2, HCP_A3 and DIAMOND_A4, the lattices with a coordination number in the ATAT database.

```py
from jobflow import run_locally

from atomate2.forcefields.flows.calphad import CalphadMaker

maker = CalphadMaker.from_force_field_name(
    "MACE-MP-0", melt_temperature=4500, liquid_temperature=2800
)
maker.lattices = ["FCC_A1", "HCP_A3", "NI3SN_D019", "NI4MO_D1A", "LIQUID"]
maker.terms = {
    "FCC_A1": ["1,0", "2,0"],
    "HCP_A3": ["1,0", "2,0"],
    "NI3SN_D019": ["1,0:1,0", "2,0:1,0"],
    "NI4MO_D1A": ["1,0:1,0", "2,0:1,0"],
    "LIQUID": ["1,0", "2,0"],
}
flow = maker.make(["Ni", "Re"])
responses = run_locally(flow, create_folders=True)
tdb = responses[flow.output.uuid][1].output.tdb
```

The liquid temperatures depend on the system, so there are no defaults.
Choose `melt_temperature` high enough that every composition melts with the force field.
All compositions are then run at the same `liquid_temperature`.
Energies taken at a different temperature for each composition would add the different heat capacities of the liquids to the mixing energy.
The liquid mixing terms still depend on `liquid_temperature`.
For Ni-Re with GRACE-2L-OMAT, L0 of the liquid changes by about −3.7 J/mol per K.
Choose `liquid_temperature` as low as possible while every composition stays liquid during the run, which may be below the melting point of the pure elements.
Check `mean_squared_displacement` of each liquid calculation in the output.
In a liquid it grows with the length of the run.
In a crystal it stays at the size of the thermal vibrations, well below 1 Å².
A liquid that crystallizes during the run also drops in energy, which shows in the energies of the liquid MD job.
`energy_standard_error` of each liquid calculation is the statistical error of its energy, from five blocks of the liquid MD.
In our Co-Ni and Cr-V runs it was 0.4 to 2 meV/atom, about as large as the scatter between runs with different random seeds.
If it is too large, run the liquid MD longer or average the energies of several runs.
Check also `is_force_converged` and `relaxation_strain` of each solid calculation.
The ATAT `checkrelax` help calls a `relaxation_strain` above 0.1 too large for a cluster expansion.
The fit job gives a warning for each solid where one of these two checks fails.
`imaginary_fraction` of each solid calculation is the part of its phonon frequencies on the q-point mesh that are imaginary.
If it is above `max_imaginary_fraction`, 0.03 by default, for one SQS of a lattice, that lattice is fitted to the energies only and the fit job gives a warning.
BCC_A2 is not in the default lattices.
A BCC SQS of elements that are not stable in BCC can collapse during the relaxation, so check its `relaxation_strain` if you add it.

`terms` sets the lines of the `sqs2tdb` `terms.in` file of each lattice.
Each line has the form `order,level`, with one pair per sublattice separated by `:`.
Order 1 gives the end members and order 2 the binary interactions.
Level is the highest Redlich-Kister order.
The default `["1,0", "2,1"]` fits L0 and L1, which needs SQS level 2 or higher.
At level 2 the ordered lattices have too few SQS for L1, so they take L0 only.
If ordered lattices are fitted, fit L0 only for the other lattices as well.
In the Ni-Re tutorial, L1 for HCP_A3 with L0 for NI3SN_D019 made NI3SN_D019 stable up to about 3000 K.
The ordered lattices need the lattices of their pure element end members.
If an ordered lattice is fitted, the stable lattice of each element must be fitted too.
The fit job stops with an error otherwise.

For lattices in the SGTE database, such as FCC_A1, HCP_A3 and LIQUID, `sqs2tdb` takes the free energies of the pure elements from SGTE.
Only the mixing terms come from the force field, so the melting points of the pure elements are those of SGTE.
The liquid mixing terms are the excess energies at `liquid_temperature`, used at all temperatures.
They change with `liquid_temperature`, so the liquid has an excess heat capacity.
Its excess entropy then cannot be zero at all temperatures, and the fit leaves it out.

Known limitations:

- The workflow targets ambient pressure. The solid cells are relaxed and the liquid MD runs at zero pressure, and the SGTE free energies of the pure elements are for 1 bar. So the TDB file does not describe phase diagrams at high pressure.
- An ordered lattice takes the energy of each pure element end member, relative to the stable lattice of the element, from the force field. FCC_A1 and HCP_A3 take the energy of a pure element from SGTE. So pure Re on FCC sites can have a different free energy in NI4MO_D1A than in FCC_A1.
- GAMMA_L12 cannot be fitted. Its ATAT database links to FCC_A1 folders that `sqs2tdb` does not create.
- The fit job must run in an empty folder, for example with `create_folders=True` in `run_locally`.
- The liquid MD job stores the structure of every tenth step. With 864 atoms this is about 190 MB per liquid, so use a job store with a separate data store.

The TDB file can be read with [pycalphad](https://pycalphad.org), which is installed separately:

```py
from pycalphad import Database, binplot, variables as v

db = Database.from_string(tdb, fmt="tdb")
binplot(
    db,
    ["NI", "RE"],
    list(db.phases),
    {v.X("RE"): (0, 1, 0.01), v.T: (300, 3600, 10), v.P: 101325, v.N: 1},
)
```

## Notes on FairChem (Meta) models {#fairchem-notes}

The FAIRChem models provided by Meta require extra authentication via HuggingFace:
1. Request access to the UMA models [via HuggingFace](https://huggingface.co/facebook/UMA). You will need to set up a HuggingFace account. You will need to receive approval for the UMA models to proceed.
2. Install the HuggingFace CLI with `pip install 'huggingface_hub'`.
3. Run `huggingface-cli login` from a shell to authenticate your session. You will need to set up an access token.
4. You can now use the FAIRChem calculators. The general syntax for setting up a FAIRChem calculator in `atomate2` is:
```py
calculator_kwargs = {
    "predict_unit": {"model_name": "uma-s-1p1"},
    "task_name": "omat",
}
```

`atomate2` will then set up a `FAIRChemCalculator`:
```py
from atomate2.forcefields.utils import MLFF, _DEFAULT_CALCULATOR_KWARGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip

predict_unit_kwargs = calculator_kwargs.pop(
    "predict_unit", _DEFAULT_CALCULATOR_KWARGS[MLFF.FAIRChem]["predict_unit"]
)
calculator = FAIRChemCalculator(
    pretrained_mlip.get_predict_unit(**predict_unit_kwargs),
    **{k: v for k, v in calculator_kwargs.items() if k != "predict_unit"},
)
```

The default in `atomate2` is the OMat24 model with `uma-s-1p1`.

To use FAIRChem in a workflow, set `force_field_name="FAIRChem"`.
The `calculator_kwargs` are optional. The values below are the defaults; change them to use another model or task:

```py
from jobflow import run_locally
from pymatgen.core import Lattice, Structure

from atomate2.forcefields.jobs import ForceFieldRelaxMaker

structure = Structure.from_spacegroup(
    "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
).get_primitive_structure()

job = ForceFieldRelaxMaker(
    force_field_name="FAIRChem",
    calculator_kwargs={
        "predict_unit": {"model_name": "uma-s-1p1"},
        "task_name": "omat",
    },
).make(structure)

run_locally(job, create_folders=True)
```

## Notes on MACE-Field {#mace-field-notes}

[MACE-Field](https://doi.org/10.1103/b116-xy8k) gives the Born effective charges and the high-frequency dielectric tensor of inorganic crystals.
`ForceFieldDielectricMaker` computes them.
The phonon workflows use them for the non-analytical correction when `ForceFieldDielectricMaker` is set as `born_maker`.

MACE-Field is a fork of MACE that installs as `mace_torch`, so it replaces MACE.
Install it with `pip install git+https://github.com/mdi-group/mace-field.git@45d5c5fa7b40a155855b3d155df1760e36849e64`, the commit atomate2 is tested with.
The fork also runs the MACE foundation models, so the forces can come from MACE-OMAT in the same environment.
The model file has to be downloaded from the [MACE-Field releases](https://github.com/mdi-group/mace-field/releases).
There is no default model, so `model` must be set.
Give its absolute path, since each job runs in its own folder:

```py
from pymatgen.core import Lattice, Structure

from atomate2.forcefields.flows.phonons import PhononMaker
from atomate2.forcefields.jobs import ForceFieldDielectricMaker

structure = Structure.from_spacegroup(
    "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
).get_primitive_structure()

flow = PhononMaker.from_force_field_name(
    "MACE_MP_0",
    calculator_kwargs={"model": "medium-omat-0"},
    born_maker=ForceFieldDielectricMaker(
        calculator_kwargs={"model": "/path/to/MACEField-MH-0-omat-dielectric.model"}
    ),
).make(structure)
```

Born charges from VASP can be passed to `make` as `born` and `epsilon_static`.
They must be in the same order as the sites of the structure.

Limitations:

- Both tensors are computed at zero electric field by default. The dielectric tensor is the clamped-ion one, 1 + chi, with chi the electronic susceptibility of the model.
- The model has the heads "mp-dielectric", "mp-ferroelectric" and "pt_head". "mp-dielectric" is used by default.
- The model runs on the CPU unless `device` is set in `calculator_kwargs`.
- The fork reports itself as `mace-torch` 0.3.15, so this is the `forcefield_version` in the output.

```{warning}
This feature is new and has not been tested widely.
It might still change in future versions.
```

We compared the "mp-dielectric" head with the DFPT results in the Materials Project's Harmonic Phonon Database.
The 50 materials have no Materials Project dielectric data, so they are likely not in the training data of MACE-Field.
The Born charges are off by 0.26 e on average, about 11%.
The high-frequency dielectric constants are off by 8% on average, and by more than 20% for 2 of the 50 materials.

## Phonons with forcefields that are not equivariant {#phonon-equivariance-notes}

The phonopy-based phonon workflows displace one atom by 0.01 Å and compute the force constants from the forces of the displaced supercells.
This assumes that the forces in the undisplaced supercell are zero.
An equivariant model such as MACE gives zero forces in a symmetric structure.
For MgO, MACE-OMAT-0-medium gives forces below 1e-13 eV/Å.
UPET is not equivariant.
In six structures relaxed with `fix_symmetry=True`, UPET leaves forces of 4e-3 to 4e-2 eV/Å in the undisplaced supercell.
The displacement turns these forces into large imaginary modes at Gamma.
UPET can average its predictions over rotations with `rotational_average_order` in `calculator_kwargs`.
This makes each force call 30 to 100 times slower for orders 1 and 3.

Before using a new forcefield for phonons, compute the forces in the undisplaced supercell of a relaxed symmetric structure.
If they are not close to zero, use the symmetrization of the model if it has one, or a model that is equivariant.
