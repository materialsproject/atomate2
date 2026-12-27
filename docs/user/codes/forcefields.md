(codes.forcefields)=

# Machine Learning forcefields / interatomic potentials

`atomate2` includes an interface to a few common machine learning interatomic potentials (MLIPs), also known variously as machine learning forcefields (MLFFs), or foundation potentials (FPs) for universal variants.
These can be installed using `pip install 'atomate2[ase]'`.

***As of `atomate2==0.1.2`, all forcefield packages are opt-in only. You must install those forcefields which you plan to use.***

Running `pip install 'atomate2[forcefields-demo]'` will install the `chgnet` package to permit you to try the forcefield jobs/workflows.
You can then install additional forcefield libraries.

If you need a sense of which forcefields are compatible, you can use the [pyproject.toml](https://github.com/materialsproject/atomate2/blob/a8bc6505e439503a114f5346aec916aafae7f27b/pyproject.toml#L90) to see which versions are grouped together for testing.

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

(vibroml-forcefields)=

## VibroML workflows with forcefields

[VibroML](https://github.com/rogeriog/VibroML) workflows analyse the dynamical stability of a structure, remove its imaginary modes by soft-mode following or a genetic-algorithm (GA) search, and test the stability with molecular dynamics.
The phonons are computed by the atomate2 force-field `PhononMaker` (phonopy), and VibroML analyses the stored force constants.
Install the optional extra together with the forcefield of your choice:

```bash
pip install 'atomate2[vibroml]'
```

The procedure, the parameters and the outputs of the soft-mode following and GA workflows are described in the section "VibroML: dynamical stability and soft-mode following" of the [VASP documentation](vasp.md); the maker classes are the same, with the same parameters.
Here only the force-field constructor and the force-field-specific features are described.

### Phonon stability analysis

`analyze_phonon_stability` analyses the force constants of a force-field phonon calculation (the force-field `PhononMaker` stores them by default):

```python
from atomate2.common.jobs.vibroml import analyze_phonon_stability
from atomate2.forcefields.flows.phonons import PhononMaker
from jobflow import Flow
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

phonon_flow = PhononMaker.from_force_field_name(
    "MACE_MP_0", calculator_kwargs={"model": "medium-omat-0"}
).make(structure)
stability = analyze_phonon_stability(phonon_flow.output, threshold=-0.1)
flow = Flow([phonon_flow, stability])
```

The arguments, the output (`PhononStabilityDoc`) and the scope of the stability criterion are described in the VibroML section of the [VASP documentation](vasp.md).

### Soft-mode following

`SoftModeFollowingMaker.from_force_field_name` creates the maker with the same forcefield for the phonons and for the relaxations of the distorted structures.

```python
from atomate2.forcefields.flows.vibroml import SoftModeFollowingMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

maker = SoftModeFollowingMaker.from_force_field_name(
    "MACE_MP_0",
    calculator_kwargs={"model": "medium-omat-0"},
    max_iterations=3,
)
flow = maker.make(structure)
```

The arguments of `from_force_field_name` are

- `force_field_name` and `calculator_kwargs`: as for any forcefield job,
- `relax_kwargs`: keyword arguments of the ASE relaxer of the distorted structures (default `{"fmax": 1e-3}`),
- `phonon_kwargs`: additional arguments of the force-field `PhononMaker`, for example `{"min_length": 15.0}`,
- `slab`: 2D slab (see below),
- any other keyword argument of the maker (`threshold`, `amplitudes`, `max_soft_modes`, `max_iterations`, `max_atoms`, `energy_tolerance`, `max_energy_drop`).

The phonon maker relaxes each structure before computing its phonons, so the input structure does not need to be relaxed.
The distorted structures are relaxed with BFGS, with up to 2000 steps, because the energy surface along a soft mode is flat and FIRE often stops before reaching the minimum.

To start from an existing force-field phonon calculation (which stores the force constants by default), use `make_from_phonon_doc`:

```python
from atomate2.forcefields.flows.phonons import PhononMaker
from jobflow import Flow

phonon_flow = PhononMaker.from_force_field_name(
    "MACE_MP_0", calculator_kwargs={"model": "medium-omat-0"}
).make(structure)
flow = Flow([phonon_flow, maker.make_from_phonon_doc(phonon_flow.output)])
```

The same forcefield and settings must be used for the phonon calculation and the maker, because the energies of the distorted structures are compared with the relaxed reference.

### GA search

`GASoftModeMaker` has the same constructor and reproduces the GA of the VibroML command line (`--method ga`, population 100, 50 offspring, 3 generations, mutation rate 0.2).

```python
from atomate2.forcefields.flows.vibroml import GASoftModeMaker

ga_flow = GASoftModeMaker.from_force_field_name(
    "MACE_MP_0",
    calculator_kwargs={"model": "medium-omat-0"},
    seed=42,
    exclude_decomposed=True,
).make(structure)
```

Relaxed structures are labelled `distortion`, `reconstruction` or `decomposed` against the initial structure in `structure_class`.
With `exclude_decomposed=True` the GA does not select decomposed structures; by default they are only labelled.

### 2D materials

For a 2D slab, with vacuum along the third lattice vector (perpendicular to the first two), use `slab=True`.

```python
slab_maker = SoftModeFollowingMaker.from_force_field_name(
    "MACE_MP_0", calculator_kwargs={"model": "medium-omat-0"}, slab=True
)
flow = slab_maker.make(slab_structure)
```

With `slab=True`, the stability analysis uses a 2D q-mesh and band path, and the phonon and distortion supercells are repeated in the plane only.
All cell relaxations (of the initial structure in the phonon maker and of the distorted structures) use the strain mask `[1, 1, 0, 0, 0, 1]` of the cell filter, which keeps the vacuum axis fixed.

### Reading the results

The output of the soft-mode following and GA flows is a `SoftModeFollowingDoc`.

- `stop_reason` is `stable`, `no_lower_energy_distortion`, `no_candidates` or `max_iterations`.
- `is_dynamically_stable` and `final_stability` give the stability of the final structure.
- `energy_change_per_atom` is the energy of the final structure relative to the relaxed input structure, in eV/atom.
- `iterations[i].candidates` lists the relaxed distortions of iteration `i`, each with `energy_change`, `status` and `structure_class`; `iterations[i].selected_candidate` is the index of the candidate followed.

If a flow is run locally, the final document is obtained by resolving the output of the flow against the store; the `JobStore` needs a `"data"` additional store:

```python
from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore

store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
run_locally(flow, store=store, create_folders=True, ensure_success=True)
doc = flow.output.resolve(store)

print(doc.stop_reason, doc.is_dynamically_stable, doc.energy_change_per_atom)
for iteration in doc.iterations:
    for candidate in iteration.candidates:
        print(
            iteration.iteration,
            candidate.label,
            candidate.energy_change,
            candidate.structure_class,
        )
```

### MD stability

`MDStabilityMaker` runs the MD protocol of the VibroML command line (`--method md_stability`) with a forcefield and gives a stability verdict.
The structure is repeated into a supercell with Maxwell-Boltzmann velocities at 10 K, and three stages with a time step of 1 fs follow:

1. NVT heating with a Berendsen thermostat from 1 K to `temperature` over 70 % of the stage,
2. NPT equilibration,
3. NPT production.

The NPT stages use the ASE NPT dynamics (Nosé-Hoover thermostat with 50 fs, Parrinello-Rahman barostat with `pfactor` 75 fs<sup>2</sup>).
`equilibration_fraction` of the total `time` is used for equilibration, split equally between the NVT and NPT stages.

```python
from atomate2.forcefields.flows.vibroml import MDStabilityMaker

md_flow = MDStabilityMaker(
    force_field_name="MACE_MP_0",
    calculator_kwargs={"model": "medium-omat-0"},
    supercell_matrix=(3, 3, 3),
    temperature=300.0,
    pressure=0.0,
    time=10.0,
    equilibration_fraction=0.2,
    seed=1,
).make(structure)
```

The parameters and defaults are

- `supercell_matrix`: diagonal of the supercell matrix (default `(2, 2, 2)`),
- `temperature` in K (300) and `pressure` in GPa (0),
- `time`: total simulated time in ps (10),
- `equilibration_fraction` (0.2),
- `slab`: 2D slab, with no barostat along the third lattice vector (`False`),
- `rmsd_threshold` (1.0 Å), `volume_threshold` (6.0 %) and `rdf_threshold` (0.5) of the criteria below,
- `seed`: seed of the initial velocities.

The structure should be relaxed with the same forcefield.
The output is an `MDStabilityDoc`.
`verdict` is `STABLE` or `UNSTABLE` and `confidence` is `HIGH`, `MODERATE` or `LOW`, from four criteria stored in `criteria`:

- `rmsd_stable`: the mean RMSD from the initial supercell is below `rmsd_threshold` and does not increase,
- `volume_stable`: the largest volume fluctuation is below `volume_threshold`,
- `rdf_stable`: the radial distribution function of the averaged structure correlates with that of the initial structure above `rdf_threshold`,
- `symmetry_stable`: the averaged structure keeps the space group of the initial structure at some tolerance between 0.01 and 1 Å.

`reasoning` has one line per criterion, and the metrics behind them are stored as `rmsd_mean`, `volume_max_change`, `rdf_correlation`, `symmetry_sweep` and the energy statistics `energy_mean`, `energy_std` and `energy_drift`.
The averaged structure of the production run is `averaged_structure`, which is stored in the `"data"` store of the `JobStore`.

The verdict of a small cell or a short run can be borderline, in particular for the RDF and symmetry criteria.
For production use, supercells of a few hundred atoms and a time of at least 10 ps are recommended.

For a 2D slab, `MDStabilityMaker(slab=True, supercell_matrix=(3, 3, 1), ...)` applies no barostat along the vacuum axis.

### Custom calculators

`force_field_name` also accepts a dictionary that gives the location of any ASE calculator, as in [Using custom calculators](#custom-calculators).
The tests of these workflows use ASE's EMT in this way:

```python
EMT = {"@module": "ase.calculators.emt", "@callable": "EMT"}

maker = SoftModeFollowingMaker.from_force_field_name(
    EMT, phonon_kwargs={"min_length": 8.0}
)
```

### Citation

If you use these workflows, please cite VibroML:
R. A. Gouvêa and G.-M. Rignanese, *VibroML: an automated toolkit for high-throughput vibrational analysis and dynamic instability remediation of crystalline materials using machine-learned potentials*, [arXiv:2604.27685](https://arxiv.org/abs/2604.27685) (2026).
