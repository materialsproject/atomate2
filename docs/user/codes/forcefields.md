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
- `calculator_meta`: use this instead of `force_field_name` if your forcefield is not in the table. See {ref}`Using custom calculators <custom-calculators>` below.
- `calculator_kwargs`: settings for the calculator, for example the model to load. Many forcefields in the table come with default settings. Any setting you give here takes precedence.
- `task_document_kwargs`: extra settings for the output document. For relaxations and static calculations, please use `ionic_step_data` and `store_trajectory` instead, as this parameter is deprecated there.

## Using predefined forcefields supported via `atomate2.forcefields.utils.MLFF`

Support is provided for the following models, which can be selected using `atomate2.forcefields.utils.MLFF`, as shown in the table below (in alphabetical order):
**You need only install packages for the forcefields you wish to use.**

| Forcefield Name | `MLFF` | Reference | Description |
| ---- | ---- | ---- | ---- |
| Allegro | `Allegro` | [10.1038/s41467-023-36329-y](https://doi.org/10.1038/s41467-023-36329-y) | General architecture. A model trained for the system of interest has to be provided. |
| CHGNet | `CHGNet` | [10.1038/s42256-023-00716-3](https://doi.org/10.1038/s42256-023-00716-3) | Pretrained universal model. Magnetic moments are predicted as well. |
| DeepMD | `DeepMD` | [10.1103/PhysRevB.108.L180104](https://doi.org/10.1103/PhysRevB.108.L180104) | General architecture (Deep Potential). A model trained for the system of interest has to be provided. |
| FAIRChem | `FAIRChem` | [Meta's FAIRChem Github](https://github.com/facebookresearch/fairchem) | Pretrained universal models (UMA) by Meta. Access has to be requested, {ref}`see notes below <fairchem-notes>`. |
| Gaussian Approximation Potential (GAP) | `GAP` | [10.1103/PhysRevLett.104.136403](https://doi.org/10.1103/PhysRevLett.104.136403) | General architecture. A model trained for the system of interest has to be provided. |
| M3GNet | `M3GNet` | [10.1038/s43588-022-00349-3](https://doi.org/10.1038/s43588-022-00349-3) | Pretrained universal model. |
| MACE-Field | `MACE_FIELD` | [10.1103/b116-xy8k](https://doi.org/10.1103/b116-xy8k) | Only Born effective charges and the dielectric tensor are computed, with `ForceFieldDielectricMaker`. {ref}`See notes below <mace-field-notes>`. |
| MACE-MP-0 | `MACE` or `MACE_MP_0` (recommended) | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Pretrained universal model. `MACE` is still accepted, but `MACE_MP_0` is recommended. |
| MACE-MP-0b3 | `MACE_MP_0B3` | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Pretrained universal model. |
| MACE-MPA-0 | `MACE_MPA_0` | [10.1063/5.0297006](https://doi.org/10.1063/5.0297006) | Pretrained universal model. |
| MatPES-PBE | `MATPES_PBE` | [10.48550/arXiv.2503.04070](https://doi.org/10.48550/arXiv.2503.04070) | Pretrained universal model, trained on the MatPES data set at the PBE level. |
| MatPES-r<sup>2</sup>SCAN | `MATPES_R2SCAN`| [10.48550/arXiv.2503.04070](https://doi.org/10.48550/arXiv.2503.04070) | Pretrained universal model, trained on the MatPES data set at the r<sup>2</sup>SCAN level. |
| MatterSim | `MatterSim` | [arXiv:2405.04967](https://arxiv.org/abs/2405.04967) | Pretrained universal model. |
| Neuroevolution Potential (NEP) | `NEP` | [10.1103/PhysRevB.104.104309](https://doi.org/10.1103/PhysRevB.104.104309) | General architecture. A model trained for the system of interest has to be provided. |
| Neural Equivariant Interatomic Potentials (Nequip) | `Nequip` | [10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5) | General architecture. A model trained for the system of interest has to be provided. |
| SevenNet | `SevenNet` | [10.1021/acs.jctc.4c00190](https://doi.org/10.1021/acs.jctc.4c00190) | Pretrained universal model. |
| Universal Point Edge Transformer (UPET) | `UPET` | [10.1038/s41467-025-65662-7](https://doi.org/10.1038/s41467-025-65662-7) | Pretrained universal model. The model is not equivariant, {ref}`see the notes on phonons <phonon-equivariance-notes>`. |

The packages to be installed and the default settings of each forcefield are listed in the following table.
Other settings can be passed with `calculator_kwargs`.
File paths should be given as absolute paths, since each job is run in its own folder.

| Forcefield | Package (`pip install …`) | Default model and notes |
| ---- | ---- | ---- |
| Allegro | `nequip-allegro` | No default model. The path of a compiled model file has to be given with `compile_path`. Not tested in CI at the moment. |
| CHGNet | `chgnet` or `matgl` | If `chgnet` is installed, its default model (trained on MPtrj) is used, even if `matgl` is installed as well. Otherwise, the `matgl` model `CHGNet-PyG-MatPES-PBE-2025.2.10` (trained on MatPES-PBE) is used. The two models give different results, {ref}`see the notes below <matgl-notes>`. |
| DeepMD | `deepmd-kit` | No default model. The path of a model file has to be given with `model`. In the tests, [UniPero](https://github.com/sliutheorygroup/UniPero), a model for perovskite oxides, is used. |
| FAIRChem | `fairchem-core` | `uma-s-1p1` with the task `omat`. Access to the models has to be requested first, see {ref}`the notes below <fairchem-notes>`. Not tested in CI at the moment. |
| GAP | `quippy-ase` | By default, a file `gap.xml` is read with `args_str="IP GAP"`. The path of the file should be given with `param_filename`. |
| M3GNet | `matgl` | `M3GNet-PES-MatPES-PBE-2025.2`, {ref}`see the notes below <matgl-notes>`. |
| MACE-Field | MACE-Field fork, see {ref}`the notes below <mace-field-notes>` | No default model. The path of the model file has to be given with `model`. |
| MACE-MP-0, MACE-MP-0b3, MACE-MPA-0 | `mace-torch`, and `torch-dftd` for the optional dispersion correction | `medium`, `medium-0b3` and `medium-mpa-0` |
| MatPES-PBE, MatPES-r<sup>2</sup>SCAN | `matgl` | TensorNet, version 2025.2. Another architecture or version can be selected with `architecture` and `version`. |
| MatterSim | `mattersim` | The default model of the package is used. Not tested in CI at the moment. |
| NEP | `calorine` | By default, a file `nep.txt` is read. The path of the file should be given with `model_filename`. |
| Nequip | `nequip` | No default model. The path of a compiled model file has to be given with `compile_path`. Not tested in CI at the moment. |
| SevenNet | `sevenn` | `7net-0` |
| UPET | `upet` | `pet-mad-s`, version 1.5.0 |

(custom-calculators)=
## Using custom calculators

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

(matgl-notes)=
## Notes on CHGNet, M3GNet and MatPES models

The M3GNet, CHGNet and MatPES models provided by `matgl` have been retrained on the 2025.2 version of the MatPES data set.
They are therefore not identical to the models described in the original publications, which were trained on MPtrj.
The older MPtrj-trained M3GNet and CHGNet models, and the 2025.1 versions of the MatPES models, can be used with `atomate2==0.1.3`.

For CHGNet, two packages are supported.
If the `chgnet` package is installed, its own model, trained on MPtrj, is always used, even if `matgl` is installed as well.
The `matgl` model is only used if `chgnet` is not installed.
To use the `matgl` model, `chgnet` should therefore be left out of the environment.

In the output document, the same forcefield name (`MLFF.CHGNet`) is recorded in both cases.
The model that was used can only be identified from `forcefield_version`, which contains the version of either `chgnet` or `matgl`.

(fairchem-notes)=
## Notes on FairChem (Meta) models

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

(mace-field-notes)=
## Notes on MACE-Field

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

(phonon-equivariance-notes)=
## Phonons with forcefields that are not equivariant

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
