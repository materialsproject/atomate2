(codes.vasp)=

# VASP

At present, most workflows in atomate2 use the Vienna *ab initio* simulation package
(VASP) as the density functional theory code.

By default, the input sets used in atomate2 differ from the input sets used in atomate1
and are inconsistent with calculations performed in the Materials Project. The primary
differences are:

- Use of the PBEsol exchange–correlation functional instead of PBE.
- Use of up-to-date pseudopotentials (PBE_54 instead of PBE_52).

```{warning}
The different input sets used in atomate2 mean total energies cannot be compared
against energies taken from the Materials Project unless the default settings are
modified accordingly.
```

## Configuration

These workflows require VASP to be installed and on the path. Furthermore, the pymatgen
package is used to write VASP input files such as POTCARs. Accordingly, pymatgen
must be aware of where the pseudopotentials are installed. Please see the [pymatgen
POTCAR setup guide](https://pymatgen.org/installation.html#potcar-setup) for more
details.

All settings for controlling VASP execution can be set using the `~/.atomate2.yaml`
configuration file or using environment variables. For more details on configuring
atomate2, see the [Installation page](installation).

The most important settings to consider are:

- `VASP_CMD`: The command used to run the standard version of VASP. I.e., something like
  `mpi_run -n 16 vasp_std > vasp.out`.
- `VASP_GAMMA_CMD`: The command used to run the gamma-only version of VASP.
- `VASP_NCL_CMD`: The command used to run the non-collinear version of VASP.
- `VASP_INCAR_UPDATES`: Updates to apply to VASP INCAR files. This allows you to
  customise input sets on different machines, without having to change the submitted
  workflows. For example, you can set certain parallelization parameters, such as
  NCORE, KPAR etc.
- `VASP_VDW_KERNEL_DIR`: The path to the VASP Van der Waals kernel.

## FAQs

<b>How can I update the Custodian handlers used in a VASP job?</b>
- Every `Maker` which derives from `BaseVaspMaker` (see below) has a `run_vasp_kwargs` kwarg.
So, for example, to run a `StaticMaker` with only the `VaspErrorHandler` as the custodian handler, you would do this:

```py
from atomate2.vasp.jobs.core import StaticMaker
from custodian.vasp.handlers import VaspErrorHandler

maker = StaticMaker(run_vasp_kwargs={"handlers": [VaspErrorHandler]})
```

<b>How can I change the other Custodian settings used to run VASP?</b>
- These can be set through `run_vasp_kwargs.custodian_kwargs`:

```py
maker = StaticMaker(
    run_vasp_kwargs={
        "custodian_kwargs": {
            "max_errors_per_job": 5,
            "monitor_freq": 100,
        }
    }
)
```
For all possible `custodian_kwargs`, see the [`Custodian` class](https://github.com/materialsproject/custodian/blob/aa02baf5bc2a1883c5f8a8b6808340eeae324a99/src/custodian/custodian.py#L68).
NB: You cannot set the following four `Custodian` fields using `custodian_kwargs`: `handlers`, `jobs`, `validators`, `max_errors`, and `scratch_dir`.

<b>Can I change how VASP is run for each per-`Maker`/`Job`?</b>
Yes! Still using the `run_vasp_kwargs` and either the `vasp_cmd`, which represents the path to (and including) `vasp_std`, and `vasp_gamma_cmd`, which is the path to `vasp_gam`:

```py
maker = StaticMaker(run_vasp_kwargs={"vasp_cmd": "/path/to/vasp_std"})
```

<b>How can I use non-colinear VASP?</b>
The same method as before applies, you can simply set:

```py
vasp_ncl_path = "/path/to/vasp_ncl"
maker = StaticMaker(
    run_vasp_kwargs={"vasp_cmd": vasp_ncl_path, "vasp_gamma_cmd": vasp_ncl_path}
)
```

<b>How can I update the magnetic moments (MAGMOM) tag used to start a calculation?</b>
You can specify MAGMOM using a `dict` of defined values, such as:

```py
from pymatgen.io.vasp.sets import MPRelaxSet

vis = MPRelaxSet(user_incar_settings={"MAGMOM": {"In": 0.5, "Ga": 0.5, "As": -0.5}})
```
You can also specify different magnetic moments for different oxidation states, such as `{"Ga3+": 0.25}`.
However, note that `"Ga0+"`, which has been assigned zero-valued oxidation state, is distinct from `"Ga"`, which has not been assigned an oxidation state.

Alternatively, MAGMOM can be set by giving a structure assigned magnetic moments: `structure.add_site_property("magmom", list[float])`.
This will override the default MAGMOM settings of a VASP input set.

(vasp_workflows)=

## List of VASP workflows

```{eval-rst}
.. csv-table::
   :file: vasp-workflows.csv
   :widths: 40, 20, 40
   :header-rows: 1
```

### Static

A static VASP calculation (i.e., no relaxation).

### Relax

A VASP relaxation calculation. Full structural relaxation is performed.

### Tight Relax

A VASP relaxation calculation using tight convergence parameters. Full structural
relaxation is performed. This workflow is useful when small forces are required, such
as before calculating phonon properties.

### Dielectric

A VASP calculation to obtain dielectric properties. The static and high-frequency
dielectric constants are obtained using density functional perturbation theory.

### Transmuter

A generic calculation that transforms the structure (using one of the
{obj}`pymatgen.transformations`) before writing the input sets. This can be used to
perform many structure operations such as making a supercell or symmetrising the
structure.

### HSE06 Static

A static VASP calculation (i.e., no relaxation) using the HSE06 exchange correlation
functional.

### HSE06 Relax

A VASP relaxation calculation using the HSE06 functional. Full structural relaxation
is performed.

### HSE06 Tight Relax

A VASP relaxation calculation using tight convergence parameters with the HSE06
functional. Full structural relaxation is performed.

### Double Relax

Perform two back-to-back relaxations. This can often help avoid errors arising from
[Pulay stress](https://www.vasp.at/wiki/index.php/Pulay_stress).

In short: While the cell size, shape, symmetry, etc. can change during a relaxation, the *k* point grid does not change with it.
Additionally, the number of plane waves is held constant during a relaxation.
Both features lead to artificial (numerical) stress due to under-convergence of a relaxation with respect to the basis set.
To avoid this, we perform a single relaxation, and input its final structure to another relaxation calculation.
At the start of the second relaxation, the *k*-point mesh and plane waves are adjusted to reflect the new symmetry of the cell.

### Materials Project structure optimization

The Materials Project hosts a large database of, among other physical properties, optimized structures and their associated total energy, formation enthalpy, and basic electronic structure properties.
To generate this data, the Materials Project uses a simple double-relaxation followed by a final static calculation.
While in principle, if the second relaxation calculation is converged, a final static calculation would not be needed.
However, the second relaxation may have residual Pulay stress, and VASP averages some electronic structure data ([like the density of states](https://www.vasp.at/wiki/index.php/DOSCAR)) during a relaxation.
Thus we need to perform a final single-point (static) calculation, usually using the corrected tetrahedron method (`ISMEAR=-5`) to ensure accurate electronic structure properties.

The workflows used to produce PBE GGA or GGA+*U* and r<sup>2</sup>SCAN thermodynamic data are, respectively, `MPGGADoubleRelaxStaticMaker` and `MPMetaGGADoubleRelaxStaticMaker` in `atomate2.vasp.flows.mp`.
Moving forward, the Materials Project prefers r<sup>2</sup>SCAN calculations, but maintains its older set of GGA-level data which currently has wider coverage.
For documentation about the calculation parameters used, see the [Materials Project documentation.](https://docs.materialsproject.org/methodology/materials-methodology/calculation-details)

### Band Structure

Calculate the electronic band structure. This flow consists of three calculations:

1. A static calculation to generate the charge density.
2. A non-self-consistent field calculation on a dense uniform mesh.
3. A non-self-consistent field calculation on the high-symmetry k-point path to generate
   the line mode band structure.

```{note}
Band structure objects are automatically stored in the `data` store due to
limitations on MongoDB collection sizes.
```

### Uniform Band Structure

Calculate a uniform electronic band structure. This flow consists of two calculations:

1. A static calculation to generate the charge density.
2. A non-self-consistent field calculation on a dense uniform mesh.

```{note}
   Band structure objects are automatically stored in the `data` store due to
   limitations on MongoDB collection sizes.
```

### Line-Mode Band Structure

Calculate a line-mode electronic band structure. This flow consists of two calculations:

1. A static calculation to generate the charge density.
2. A non-self-consistent field calculation on a high-symmetry k-point path to generate
   the line mode band structure.

```{note}
Band structure objects are automatically stored in the `data` store due to
limitations on MongoDB collection sizes.
```

### HSE06 Band Structure

Calculate the electronic band structure using HSE06. This flow consists of three
calculations:

1. A HSE06 static calculation to generate the charge density.
2. A HSE06 calculation on a dense uniform mesh.
3. A HSE06 calculation on the high-symmetry k-point path using zero weighted k-points.

```{note}
Band structure objects are automatically stored in the `data` store due to
limitations on MongoDB collection sizes.
```

### HSE06 Uniform Band Structure

Calculate a uniform electronic band structure using HSE06. This flow consists of two
calculations:

1. A HSE06 static calculation to generate the charge density.
2. A HSE06 non-self-consistent field calculation on a dense uniform mesh.

```{note}
Band structure objects are automatically stored in the `data` store due to
limitations on MongoDB collection sizes.
```

### HSE06 Line-Mode Band Structure

Calculate a line-mode electronic band structure using HSE06. This flow consists of two
calculations:

1. A HSE06 static calculation to generate the charge density.
2. A HSE06 non-self-consistent field calculation on a high-symmetry k-point path to
   generate the line mode band structure.

```{note}
Band structure objects are automatically stored in the `data` store due to
limitations on MongoDB collection sizes.
```

### Relax and Band Structure

Perform a relaxation and then run the Band Structure workflow. By default, a
Double Relax relaxation is performed.

### Elastic Constant

Calculate the elastic constant of a material. Initially, a tight structural relaxation
is performed to obtain the structure in a state of approximately zero stress.
Subsequently, perturbations are applied to the lattice vectors and the resulting
stress tensor is calculated from DFT, while allowing for relaxation of the ionic degrees
of freedom. Finally, constitutive relations from linear elasticity, relating stress and
strain, are employed to fit the full 6x6 elastic tensor. From this, aggregate properties
such as Voigt and Reuss bounds on the bulk and shear moduli are derived.

See the Materials Project [documentation on elastic constants](
https://docs.materialsproject.org/methodology/elasticity/) for more details.

```{note}
It is strongly recommended to symmetrize the structure before running this workflow.
Otherwise, the symmetry reduction routines will not be as effective at reducing the
number of deformations needed.
```

### Optics

Calculate the frequency-dependent dielectric response of a material.

This workflow contains an initial static calculation, and then a non-self-consistent
field calculation with LOPTICS set. The purpose of the static calculation is to
determine i) if the material needs magnetism set, and ii) the total number of bands (the
non-scf calculation contains 1.3 * number of bands in the static calculation) as often
the highest bands are not properly converged in VASP.

### HSE06 Optics

Calculate the frequency-dependent dielectric response of a material using HSE06.

This workflow contains an initial static calculation, and then a uniform band structure
calculation with LOPTICS set. The purpose of the static calculation is to determine i)
if the material needs magnetism set, and ii) the total number of bands (the uniform
contains 1.3 * number of bands in the static calculation) as often the highest bands are
not properly converged in VASP.

### Phonons

Calculate the harmonic phonons of a material.

Initially, a tight structural relaxation is performed to obtain a structure without forces
on the atoms. Subsequently, supercells with one displaced atom are generated and accurate
forces are computed for these structures. With the help of phonopy, these forces are then
converted into a dynamical matrix. To correct for polarization effects, a correction of the
dynamical matrix based on BORN charges can be performed. Finally, phonon densities of states,
phonon band structures and thermodynamic properties are computed.

```{warning}
The current implementation of the workflow does not consider the initial magnetic moments
for the determination of the symmetry of the structure; therefore, they are removed from the structure.
```

```{note}
It is heavily recommended to symmetrize the structure before passing it to
this flow. Otherwise, a different space group might be detected and too
many displacement calculations will be generated.
It is recommended to check the convergence parameters here and
adjust them if necessary. The default might not be strict enough
for your specific case.
```

You can use the following code to start the default VASP version of the workflow:
```py
from atomate2.vasp.flows.phonons import PhononMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

phonon_flow = PhononMaker(min_length=15.0, store_force_constants=False).make(
    structure=structure
)
```

With `create_thermal_displacements=True` (the default of `PhononMaker`), the workflow also computes the thermal displacement matrices of the primitive cell from 0 to 1000 K in steps of 100 K.
They are summed on their own q-point mesh with 30000 q-points per reciprocal atom, set by `kpoint_density_thermal_displacements` in `generate_frequencies_eigenvectors_kwargs`.
phonopy shifts meshes with even numbers by half a step, which breaks the site symmetry of the matrices for face-centred and hexagonal cells, so the mesh numbers are rounded up to odd numbers.
An odd mesh contains Gamma, so the three acoustic modes at Gamma are left out.
These are the three modes at Gamma whose eigenvectors are closest to the rigid translations of the cell.
phonopy's `exclude_gamma_acoustic` takes the three modes of smallest absolute frequency, which are not the acoustic modes if an optical mode at Gamma is closer to zero.
This makes the isotropic displacement too small by an error that falls as 1/N with the mesh number N.
For 33 materials from the Materials Project without imaginary modes, the error at 300 K is 3.7% on average (at most 8.1%) with the default density.
If the mesh has imaginary modes, no thermal displacement matrices are stored by default.
With `imaginary_modes_thermal_displacements="exclude"` in `generate_frequencies_eigenvectors_kwargs`, the imaginary modes are left out, and with `"absolute"`, each one counts as a real mode of the same absolute frequency.
Both give only an estimate of the matrices.
`freq_min_thermal_displacements` (in THz) is the cutoff: modes with a frequency below it are left out, and with `"absolute"` also the imaginary modes of an absolute frequency below it.
Without imaginary modes, the default of 0 leaves out no mode, since apart from the acoustic modes at Gamma, the mesh then has no modes at zero frequency.
With imaginary modes, both options need a positive `freq_min_thermal_displacements`, since the mesh has modes with frequencies near zero where a branch crosses zero, and the term of such a mode diverges.

The force field phonon, pheasy and hiPhive workflows can take the Born charges from MACE-Field, with `ForceFieldDielectricMaker` as `born_maker`.
See the [notes on MACE-Field](forcefields.md#mace-field-notes).

#### Pheasy

Alternatively, users can accelerate the calculation of interatomic force constants using the machine-learning-based [Pheasy code](https://doi.org/10.48550/arXiv.2508.01020).
The `pheasy` extra, `pip install "atomate2[pheasy]"`, installs phonopy.
The pheasy package is not in the extra, since PyPI does not accept git URLs in extras.
Install it from git, at the commit atomate2 is tested with:
```
pip install "pheasy @ git+https://gitlab.com/hpsahasrabuddhe/pheasy.git@4c054baf2abf06a7e002f492004bea3686475222"
```
From a clone of atomate2, `pip install ".[pheasy]" --group pheasy` installs the extra and pheasy in one step. This needs pip 25.1 or newer.
The pheasy release on PyPI lacks options this workflow uses, so do not install it with `pip install pheasy`.
The workflows run pheasy with the command in the `PHEASY_CMD` setting, `pheasy` by default.
By design, these workflows have the same basic structure as the harmonic forcefield workflows and use [Phonopy](https://doi.org/10.7566/JPSJ.92.012001) in part to compute the phonon spectrum.
To use `Pheasy` in the previous example, we would replace the import string to `from atomate2.vasp.flows.pheasy import PhononMaker`.
This workflow was used to build the [Materials Project's Harmonic Phonon Database](https://next-gen.materialsproject.org/materials?has_props=phonon), described in [this preprint](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15004632/v1).
The pheasy fits can fail for a cell that is not in a standard setting, for example the primitive cell of MgO (mp-1265) as the Materials Project serves it.
For such a structure, set `use_symmetrized_structure="primitive"`, as was done for the database.

By default, this workflow does not compute anharmonic force constants, but can be extended to using the `cal_anhar_fcs` kwarg.

```{warning}
The anharmonic part of this workflow has not been tested as widely as the harmonic part.
It might still change in future versions.
```

pheasy counts the free force constants used to size the random displacement sets, with the cluster options of its fits and the symmetry of the supercell.
The displacement job runs this count with `PHEASY_CMD`.
For third- and fourth-order force constants of large, low-symmetry supercells, it can take hours.
The Materials Project's Harmonic Phonon Database was built with ALM for this count.
For the harmonic force constants, pheasy gives the same number of displaced supercells as ALM for 26,410 of the 26,413 materials of the database.
The other 3 were not counted.
For third- and fourth-order force constants, pheasy and ALM build the clusters differently, and the count follows the force constants that pheasy fits.
For a sample of 101 materials at third order and 70 at fourth order, pheasy gives the same count as ALM for 97 and 46 of them.

With `cal_anhar_fcs=True`, the anharmonic force constants are fitted with LASSO to a second set of randomly displaced supercells.
The number of these supercells is set from the number of free force constants, so that the fit has 100 force equations per free force constant.
Unless `num_disp_anhar` is set, at least 20 supercells are used, and above 600 the job stops and asks for a shorter cutoff, a larger supercell or an explicit `num_disp_anhar`. An explicit `num_disp_anhar` is used as given.
`anhar_max_order` selects third-order force constants (3, the default) or third- and fourth-order force constants (4).
`anhar_fit_methods` selects how the second-order force constants are treated.
`"cocktail"` (the default) keeps them fixed to the harmonic fit, and `"one-shot"` fits them together with the higher orders and writes the results to a `one_shot` folder.
Both can be requested in one run.
If the cross-validated LASSO penalty lands on either end of the search, `10**anhar_alpha_min` or pheasy's `1e-2`, a warning is raised.
The harmonic and anharmonic LASSO fits are seeded, so that repeated runs give the same force constants.
Both LASSO fits run with `--tol 1e-8`, since pheasy's default of `1e-4` leaves the fit unconverged, and refits on different machines then differ.
Harmonic force constants from earlier atomate2 versions can therefore differ, mostly in soft low-frequency modes.
The harmonic fit enforces Born-Huang and Huang conditions (`--rasr BHH`) in both the null-space (`-c`) and fit (`-f`) steps, falling back to Born-Huang (`BH`) and then translational invariance only (`ASR`) if the relative force error exceeds `max(1.5 * sigma_asr, 1e-4)` (`max_relative_error_ratio`) or, when the ASR baseline is below `0.01` eV/Å (`max_force_rmse`), if the force RMSE reaches `0.01` eV/Å.
With the non-analytical correction (NAC), BHH and BH are each tried first with the dipole-dipole term in these conditions ([Lin, Poncé, and Marzari](https://doi.org/10.1038/s41524-022-00920-6), pheasy `--nac 3`), so the order is BHH with the dipole term, BHH, BH with the dipole term, and BH, before falling back to ASR.
Version 1.2 of the Materials Project's Harmonic Phonon Database uses the same order with one more set after the first.
That set imposes BHH with the dipole term in the Born-Huang conditions only, and 0.05% of its entries keep it.
pheasy cannot impose this set, so it is left out.
The pinned pheasy also builds the Born-Huang and Huang null space with the dense RREF, as pheasy 0.0.2 did.
Because of the dipole term and the dense RREF, BHH and BH fits can differ from those of earlier atomate2 versions.

```{note}
Breaking change: earlier atomate2 versions changed the harmonic force constants when the band structure had imaginary modes.
First, hiPhive enforced the Huang and Born-Huang rotational sum rules.
This step dropped the interactions longer than the largest cutoff the supercell allows.
If imaginary modes remained, pheasy refit the force constants with a 10 Å cutoff for the second order.
Both steps remove long-range interactions, so they can also remove real soft modes.
For PbTiO3 (mp-19845) in the Materials Project's Harmonic Phonon Database, the soft optical mode at Gamma is at -4.40 THz in the uncut fit and at -4.58 THz in PhononDB.
The hiPhive step alone moves it to +2.35 THz.
This workflow now runs neither step, so more materials have `has_imaginary_modes=True` than with earlier versions.
A QHA flow with the pheasy `PhononMaker` as `phonon_maker` leaves out the volumes with imaginary modes and stops if fewer than 4 remain.
To keep these volumes, set `ignore_imaginary_modes=True` in the QHA maker.
```

The anharmonic force constants are written to files in the job folder and are not stored in the output document.

#### hiPhive

The same force constants can instead be fitted with [hiPhive](https://hiphive.materialsmodeling.org/), which builds a cluster expansion of the force constant potential and fits it by regression.
The `hiphive` extra, `pip install "atomate2[hiphive]"`, installs hiPhive.
[symfc](https://doi.org/10.1103/PhysRevB.110.214302), which phonopy installs, counts the free second-order force constants used to size the random displacement set.
symfc finds the symmetry with a fixed tolerance of 1e-5, so the supercell is first snapped onto its symmetry at `symprec`.
This workflow used ALM for this count before.
For all 26,413 materials of the Materials Project's Harmonic Phonon Database, symfc gives the same number of displaced supercells as ALM.
For the 17,998 of them that need the count, the number of free force constants is also the same.

To use `hiPhive` in the previous example, we would replace the import string to `from atomate2.vasp.flows.hiphive import PhononMaker`.

This workflow has only been tested on a small set of materials so far, not at high-throughput scale.
The test set is 14 Materials Project entries, two per crystal system, with forces from a machine-learned potential rather than DFT.
The notebook `tutorials/hiphive_workflow.ipynb` reproduces it.
Results on low-symmetry cells should be checked against the phonopy workflow before being trusted.
The cluster space grows faster there than the number of displacements the workflow generates, and the fit can return spurious soft modes.

### Grüneisen parameter workflow

Calculates mode-dependent Grüneisen parameters with the help of [Phonopy](https://doi.org/10.7566/JPSJ.92.012001).

Initially, a tight structural relaxation is performed to obtain a structure without
forces on the atoms. The optimized structure (ground state) is further expanded and
shrunk by 1 % (default) of its volume.
Subsequently, supercells with one displaced atom are generated for all the three structures
(ground state, expanded and shrunk volume) and accurate forces are computed for these structures.
With the help of phonopy, these forces are then converted into a dynamical matrix.
The dynamical matrices of three structures are then used as an input to the phonopy Grüneisen api
to compute mode-dependent Grüneisen parameters.

A Grüneisen workflow for VASP can be started as follows:
```python
from atomate2.vasp.flows.gruneisen import GruneisenMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

gruneisen_flow = GruneisenMaker(
    kpath_scheme="seekpath", vol=0.01, mesh=(15, 15, 15)
).make(structure=structure)
```

### Thermal expansion workflow

`CTEMaker` calculates the thermal expansion tensor from third-order force constants, with the help of [Pheasy](https://doi.org/10.48550/arXiv.2508.01020) and [phono3py](https://doi.org/10.1088/1361-648X/acd831).
It needs the `pheasy` and `phono3py` extras, `pip install "atomate2[pheasy,phono3py]"`.
It also needs pheasy from git, installed as in the Pheasy section above.
From a clone of atomate2, `pip install ".[pheasy,phono3py]" --group pheasy` installs the extras and pheasy in one step. This needs pip 25.1 or newer.

```{warning}
This workflow is new and has not been tested widely.
It might still change in future versions.
```

First, the structure is converted to the standard primitive cell, and a tight structural relaxation is performed.
The pheasy fits can fail for cells that are not in a standard setting.
Set `use_symmetrized_structure="conventional"` to use the standard conventional cell instead.
The relaxed structure is then passed to the pheasy phonon workflow and to the elastic constant workflow.
The two do not depend on each other, so a workflow manager can run them at the same time.
Neither of them relaxes the structure again, so both use the same structure.
The phonon workflow fits the third-order force constants with LASSO, on randomly displaced supercells with 0.03 Å displacements.
The phonon maker builds its supercells with `min_length=12.0`.
By default, it uses the one-shot fit, which fits the second-order force constants together with them.
The cocktail fit keeps the second-order force constants of the harmonic fit.
The thermal expansion of each fit uses the second-order force constants of that fit.
phono3py then gives the mode Grüneisen tensors on a 12x12x12 q-point mesh.
The thermal expansion tensor follows from the mode heat capacities, the Grüneisen tensors and the elastic compliance.
It is computed for each fit in `anhar_fit_methods` of the phonon maker, from 0 K to 1000 K in steps of 10 K by default.
If a frequency on the mesh is below -0.1 THz, a warning is raised and the thermal expansion of that fit is not computed.

The mode Grüneisen tensors come from the third-order force constants at the relaxed structure.
The phonon frequencies are not renormalized with temperature.
The workflow uses PBEsol by default.
The stress is more sensitive to ENCUT than the forces are, so check the ENCUT convergence of the elastic tensor for your material.
For metals, set `born_maker=None` in the phonon maker to skip the Born charge calculation.
The `compute_cte` job reads the force constant files from the folder of the pheasy fit, so it must run where that folder can be read.

A thermal expansion workflow for VASP can be started as follows:
```python
from atomate2.vasp.flows.cte import CTEMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

cte_flow = CTEMaker().make(structure=structure)
```

`update_user_incar_settings` changes the INCAR of every VASP job in the flow.
For example, this switches all of them to r2SCAN:
```python
from atomate2.vasp.powerups import update_user_incar_settings

cte_flow = update_user_incar_settings(cte_flow, {"GGA": None, "METAGGA": "R2SCAN"})
```
The Born charge job uses DFPT with `LEPSILON = True`.
Check that your VASP version runs DFPT with r2SCAN before you use this setting.

The same workflow runs with a force field via `from atomate2.forcefields.flows.cte import CTEMaker`.
`CTEMaker.from_force_field_name` sets one force field for the relaxation, the phonons and the elastic tensor.
The notebook `tutorials/cte_workflow.ipynb` runs it for MgO with MACE-OMAT-0-medium.

### Quasi-harmonic Workflow

Uses the quasi-harmonic approximation with the help of Phonopy to compute thermodynamic properties.
First, a tight relaxation is performed. Subsequently, several optimizations at different constant
volumes are performed. At each of the volumes, an additional phonon run is performed as well.
Afterwards, equation of state fits are performed with phonopy.

The following script allows you to start the default workflow for VASP with some adjusted parameters:
```python
from atomate2.vasp.flows.qha import QhaMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

qha_flow = QhaMaker(
    linear_strain=(-0.10, 0.10),
    number_of_frames=10,
).make(structure=structure)
```

### Equation of State Workflow

An equation of state (EOS) workflow has the following structure: First, a tight relaxation is performed.
Subsequently, several optimizations at different constant
volumes are performed. Additional static calculations might be performed afterwards to arrive at more
accurate energies. Then, an EOS fit is performed with pymatgen.

You can start the workflow as follows:
```python
from atomate2.vasp.flows.eos import EosMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

eos_flow = EosMaker(
    linear_strain=(-0.10, 0.10),
    number_of_frames=10,
).make(structure=structure)
```

The output of the workflow is a dictionary by default containing the energy and volume data generated with DFT,
in addition to fitted equation of state parameters for all models currently available in pymatgen
(Murnaghan, Birch-Murnaghan, Poirier-Tarantola, and Vinet/UBER).

#### Materials Project-compliant workflows

If the user wishes to reproduce the EOS data currently in the Materials Project, they should use the atomate 1-compatible `MPLegacy`-prefixed flows (and jobs and input sets). For performing updated PBE-GGA EOS flows with Materials Project-compliant parameters, the user should use the `MPGGA`-prefixed classes. Lastly, the `MPMetaGGA`-prefixed classes allow the user to perform Materials Project-compliant r<sup>2</sup>SCAN EOS workflows.

**Summary:** For Materials Project-compliant equation of state (EOS) workflows, the user should use:
* `MPGGAEosMaker` for faster, lower-accuracy calculation with the PBE-GGA
* `MPMetaGGAEosMaker` for higher-accuracy but slower calculations with the r<sup>2</sup>SCAN meta-GGA
* `MPLegacyEosMaker` for consistency with the PBE-GGA data currently distributed by the Materials Project

#### Implementation details

The Materials Project-compliant EOS flows, jobs, and sets currently use three prefixes to indicate their usage.
* `MPGGA`: MP-compatible PBE-GGA (current)
* `MPMetaGGA`: MP-compatible r<sup>2</sup>SCAN meta-GGA (current)
* `MPLegacy`: a reproduction of the atomate 1 implementation, described in
  K. Latimer, S. Dwaraknath, K. Mathew, D. Winston, and K.A. Persson, npj Comput. Materials **vol. 4**, p. 40 (2018), DOI: 10.1038/s41524-018-0091-x

  For reference, the original atomate workflows can be found here:
    * [`atomate.vasp.workflows.base.wf_bulk_modulus`](https://github.com/hackingmaterials/atomate/blob/main/atomate/vasp/workflows/presets/core.py#L564)
    * [`atomate.vasp.workflows.base.bulk_modulus.get_wf_bulk_modulus`](https://github.com/hackingmaterials/atomate/blob/main/atomate/vasp/workflows/base/bulk_modulus.py#L21)

In the original atomate 1 workflow and the atomate2 `MPLegacyEosMaker`, the k-point density is **extremely** high. This is despite the convergence tests in the supplementary information
of Latimer *et al.* not showing strong sensitivity when the "number of ***k***-points per reciprocal atom" (KPPRA) is at least 3,000.

To make the `MPGGAEosMaker` and `MPMetaGGAEosMaker` more tractable for high-throughput jobs, their input sets (`MPGGAEos{Relax,Static}SetGenerator` and `MPMetaGGAEos{Relax,Static}SetGenerator` respectively) still use the highest ***k***-point density in standard Materials Project jobs, `KSPACING = 0.22` Å<sup>-1</sup>, which is comparable to KPPRA = 3,000.

This choice is justified by Fig. S12 of the supplemantary information of Latimer *et al.*, which shows that all fitted EOS parameters (equilibrium energy $E_0$, equilibrium volume $V_0$, bulk modulus $B_0$, and bulk modulus pressure derivative $B_1$) do not deviate by more than 1.5%, and typically by less than 0.1%, from well-converged values when KPPRA = 3,000.

### VibroML: dynamical stability and soft-mode following

[VibroML](https://github.com/rogeriog/VibroML) analyses the dynamical stability of a structure from its harmonic phonons and
removes imaginary modes by following them. The phonons themselves are computed by the atomate2 phonon workflow
(phonopy); VibroML analyses the stored force constants.

The workflows are installed with the optional extra:

```bash
pip install 'atomate2[vibroml]'
```

This installs `vibroml>=0.2.1` together with the dependencies of the phonon and ASE workflows.

#### Soft-mode following

`SoftModeFollowingMaker` repeats the following steps:

1. Compute the phonons of the current structure (`PhononMaker`, which also relaxes the structure by default).
2. Analyse the stability: soft fraction, integrated curvature and instability frequency on a q-mesh, and the frequencies at the high-symmetry points. Modes below `threshold` (default -0.1 THz) are soft. As in VibroML, the analysis uses the unit cell of the phonon calculation (the structure given), not the primitive cell found by phonopy, so the q-mesh, the high-symmetry points and the supercells of the distortions refer to that cell.
3. Displace the structure along the softest modes (at most `max_soft_modes`, default 2), along +u and -u for each amplitude in `amplitudes` (default 0.1 and 0.3 Å), in supercells commensurate with the q-point (at most `max_atoms`, default 200 atoms).
4. Relax the distorted structures and the undistorted reference with `relax_maker` (`TightRelaxMaker` by default).
5. Continue from the distortion with the lowest energy, if it lowers the energy per atom by more than `energy_tolerance` (default 1e-3 eV/atom). As in VibroML, the relaxed distortion is reduced to its standard primitive cell before the next iteration (for a 2D slab, only if the reduction keeps the vacuum axis as the third lattice vector).

The flow stops when the structure is dynamically stable, when no distortion lowers the energy, when the analysis finds no soft mode at the high-symmetry points, or after `max_iterations` distortion steps (default 3).

```python
from atomate2.vasp.flows.vibroml import SoftModeFollowingMaker
from pymatgen.core.structure import Structure

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

flow = SoftModeFollowingMaker().make(structure)
```

The default `phonon_maker` is a VASP `PhononMaker` with `store_force_constants=True`, which the analysis requires.
If a custom `phonon_maker` is given, it must also store the force constants.
Relaxed distortions are excluded if they have steric clashes or an incoherent bond network, or if their energy is more than `max_energy_drop` (default 0.5 eV/atom) below the reference, which indicates decomposition.
The relaxation settings (for example the input set of `relax_maker`) must be consistent with those of the phonon maker, because the energies of distorted structures are compared with the energy of the relaxed reference.

#### Genetic-algorithm search

`GASoftModeMaker` takes the same arguments as `SoftModeFollowingMaker` and replaces the fixed distortions of each iteration by a genetic-algorithm search along the soft modes.
It reproduces the genetic algorithm of the VibroML command line (`--method ga`) with the same defaults: a first generation of `population_size=100` individuals, `num_offspring=50` individuals in each later generation, `generations=3`, `mutation_rate=0.2`, and the same bounds of the mode amplitudes, cell scales and cell angles.
An individual is a displacement along the softest mode, an admixture of the next soft mode (`mode2_ratio`), a cell transformation and a supercell.
From the second iteration on, a mutation can replace the second mode by any mode below the threshold at a high-symmetry point.
The fitness is the relaxed energy per atom, and each generation is relaxed in parallel.
After the last generation, the lowest-energy candidate of all generations is followed.
One difference from the command line concerns the iterations: when an iteration finds no candidate that lowers the energy, the command-line GA starts the next iteration again from the lowest-energy structure found so far, whereas this workflow stops with `stop_reason="no_lower_energy_distortion"`; it also stops as soon as the structure is dynamically stable.

```python
from atomate2.vasp.flows.vibroml import GASoftModeMaker

flow = GASoftModeMaker(
    population_size=50, num_offspring=25, generations=3, seed=42
).make(structure)
```

Each individual is a VASP relaxation, so the default settings generate up to 200 relaxations per iteration (100 + 2 × 50).
`seed` makes the search reproducible.

Relaxed structures are classified against the initial structure as `distortion` (same coordination), `reconstruction` (different coordination) or `decomposed` (the structure has split into fragments or formed new molecular bonds).
This is a label stored in `structure_class`; it does not affect the selection unless `exclude_decomposed=True` is set in `GASoftModeMaker`.

#### Relation to the VibroML command line

- `GASoftModeMaker` reproduces `--method ga` (same operators, parameters and defaults), except for the difference in the iterations described above; with `seed` it is also reproducible.
- `--method traditional`, a grid search over the displacement scales, isotropic cell scales and mode-2 ratios of each iteration, is the first generation of the genetic algorithm without evolution: `GASoftModeMaker(generations=1, population_size=1)` relaxes exactly this grid (`initial_displacement_scales`, `initial_cell_scales`, `initial_mode2_ratios`) and nothing else.
- `SoftModeFollowingMaker` is a lighter scheme: fixed displacement amplitudes along +u and -u of each soft mode, without cell scaling or mode mixing. It needs fewer relaxations, but it can stop in a different minimum than the grid search.
- atomate2 computes the phonons with phonopy, so the results correspond to VibroML run with its phonopy backend. With small supercells, the stability metrics on the q-mesh, and the stability of borderline structures, can differ from those of VibroML's default ASE finite differences; the frequencies at the q-points commensurate with the supercell agree. Converged supercells (the `min_length` of the phonon maker) remove the difference.

#### Starting from an existing phonon calculation

Both makers can start from the output of an existing atomate2 phonon workflow, which saves the phonon calculation of the first iteration.
The phonon workflow must store the force constants, and its structure must be relaxed with the settings of the `phonon_maker` of the VibroML maker.

```python
from atomate2.vasp.flows.phonons import PhononMaker
from atomate2.vasp.flows.vibroml import SoftModeFollowingMaker
from jobflow import Flow

phonon_flow = PhononMaker(min_length=15.0, store_force_constants=True).make(structure)

vibroml_flow = SoftModeFollowingMaker().make_from_phonon_doc(phonon_flow.output)

flow = Flow([phonon_flow, vibroml_flow])
```

Only the first iteration uses the given phonon document. Later iterations compute the phonons of the distorted structures with the `phonon_maker` of the maker.

#### Stability analysis of an existing phonon calculation

`analyze_phonon_stability` is a job that analyses the stability of any phonon calculation that stored its force constants, without any soft-mode following.
It also accepts the output of the force-field phonon workflows.

```python
from atomate2.common.jobs.vibroml import analyze_phonon_stability
from atomate2.vasp.flows.phonons import PhononMaker
from jobflow import Flow

phonon_flow = PhononMaker(min_length=15.0, store_force_constants=True).make(structure)
stability = analyze_phonon_stability(phonon_flow.output, threshold=-0.1)

flow = Flow([phonon_flow, stability])
```

For force-field phonon workflows, see {ref}`VibroML workflows with forcefields <vibroml-forcefields>`.

The arguments are `threshold` (THz), `q_mesh` (default: VibroML's adaptive mesh) and `slab` (see below).

`is_dynamically_stable` is a harmonic criterion. It is `True` if no frequency is below `threshold` on the sampled q-mesh (`q_mesh`) and at the high-symmetry points. Instabilities between the sampled q-points and anharmonic effects are not necessarily captured.

#### Outputs

The output of `analyze_phonon_stability` is a `PhononStabilityDoc` with the fields

- `is_dynamically_stable`: no frequency on the q-mesh or at the high-symmetry points below `threshold`,
- `soft_fraction`, `i_curv` and `omega_inst`: fraction of imaginary modes on the q-mesh, integrated curvature of the imaginary branches and the instability frequency,
- `min_frequency` and `min_frequency_special_points`: lowest frequency (THz) on the q-mesh and at the high-symmetry points,
- `special_points`: frequencies at each high-symmetry point,
- `soft_modes`: the softest mode of each high-symmetry point below the threshold (`label`, `q_point`, `frequency`, `supercell`, `eigenvector`),
- `soft_bands`: all modes below the threshold at the high-symmetry points.

The output of the soft-mode following flows is a `SoftModeFollowingDoc` with the fields

- `structure` and `initial_structure`: final and input structure,
- `is_dynamically_stable`: stability of the final structure,
- `stop_reason`: `stable`, `no_lower_energy_distortion`, `no_candidates` or `max_iterations`,
- `energy_change_per_atom`: energy of the final structure relative to the relaxed input structure (eV/atom),
- `iterations`: one `SoftModeIteration` per phonon analysis, with the analysed `structure`, its `soft_modes`, the relaxed `candidates` and the index `selected_candidate` of the one followed,
- `final_stability`: the `PhononStabilityDoc` of the final structure.

Each candidate (`SoftModeCandidate`) has its `label`, `q_point`, `amplitude` (negative for -u; `None` for the genetic algorithm), `supercell`, `energy_per_atom`, `energy_change` (relative to the relaxed reference), `status` (`lower`, `not_lower`, `excluded` or `failed`), `exclusion_reason` and `structure_class`.
Candidates of the genetic algorithm also have `generation` and `ga_parameters`.

If the flow is run with `run_locally`, the final document comes from a chain of replaced jobs and is obtained by resolving the flow output against the store.
The `JobStore` needs a `"data"` additional store.

```python
from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore

store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
run_locally(flow, store=store, create_folders=True, ensure_success=True)
doc = flow.output.resolve(store)
print(doc.stop_reason, doc.energy_change_per_atom)
```

#### 2D materials

For a 2D slab with vacuum along the third lattice vector (perpendicular to the first two), set `slab=True`.
The phonon analysis then uses a 2D q-mesh and band path, and the phonon and distortion supercells are repeated in the plane only.

```python
flow = SoftModeFollowingMaker(slab=True).make(slab_structure)
```

VASP relaxations cannot keep the vacuum axis fixed through a mask as the force-field relaxations do.
The relaxation of the distorted structures (`relax_maker`) and of the initial structure (`bulk_relax_maker` of the phonon maker) must be set up by the user, for example with constraints that keep the vacuum axis fixed.

#### MD stability

The molecular-dynamics stability analysis of VibroML is available only with force fields, because it uses the ASE MD protocol.
See {ref}`VibroML workflows with forcefields <vibroml-forcefields>`.

#### Citation

If you use these workflows, please cite VibroML:
R. A. Gouvêa and G.-M. Rignanese, *VibroML: an automated toolkit for high-throughput vibrational analysis and dynamic instability remediation of crystalline materials using machine-learned potentials*, [arXiv:2604.27685](https://arxiv.org/abs/2604.27685) (2026).

### LOBSTER

Perform bonding analysis with [LOBSTER](http://cohp.de/) and [LobsterPy](https://github.com/jageo/lobsterpy)

Initially, a structural relaxation is performed. Within a static run, the wave function is pre-converged
with symmetry switched on. Then, another static run with the correct number of bands and without
symmetry will be performed. The wave function will then be used for LOBSTER runs with all
available basis functions in Lobster. Then, [LobsterPy](https://github.com/jageo/lobsterpy) will perform an automatic
analysis of the output files from LOBSTER.

Please add the LOBSTER command to the `atomate2.yaml` file:

```yaml
VASP_CMD: <<VASP_CMD>>
LOBSTER_CMD: <<LOBSTER_CMD>>
```

```{note}
A LOBSTER workflow with settings compatible to LOBSTER database (Naik, A.A., et al. Sci Data 10, 610 (2023). https://doi.org/10.1038/s41597-023-02477-5 , currently being integrated into Materials Project) is also available now,
which could be used by simply importing from atomate2.vasp.flows.mp > MPVaspLobsterMaker
instead of VaspLobsterMaker. Rest of the things to execute the workflow stays same as
shown below.
```

The corresponding flow could, for example, be started with the following code:

```py
from jobflow import SETTINGS
from jobflow import run_locally
from pymatgen.core.structure import Structure

from atomate2.vasp.flows.lobster import VaspLobsterMaker
from atomate2.vasp.powerups import update_user_incar_settings

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

lobster = VaspLobsterMaker().make(structure)

# update the incar
lobster = update_user_incar_settings(lobster, {"NPAR": 4})
# run the job
run_locally(lobster, create_folders=True, store=SETTINGS.JOB_STORE)
```

There are currently three different ways available to run the workflow efficiently, as VASP and LOBSTER rely on a different parallelization (MPI vs. OpenMP).
One can use a job script (with some restrictions), or [Jobflow-remote](https://matgenix.github.io/jobflow-remote/) / [Fireworks](https://github.com/materialsproject/fireworks) for high-throughput runs.


#### Running the LOBSTER workflow without database and with one job script only

It is possible to run the VASP-LOBSTER workflow efficiently with a minimal setup.
In this case, you will run the VASP calculations on the same node as the LOBSTER calculations.
In between, the different computations you will switch from MPI to OpenMP parallelization.

For example, for a node with 48 cores, you could use an adapted version of the following SLURM script:

```bash
#!/bin/bash
#SBATCH -J vasplobsterjob
#SBATCH -o ./%x.%j.out
#SBATCH -e ./%x.%j.err
#SBATCH -D ./
#SBATCH --mail-type=END
#SBATCH --mail-user=you@you.de
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#This needs to be adapted if you run with different cores
#SBATCH --ntasks=48

# ensure you load the modules to run VASP, e.g., module load vasp
module load my_vasp_module
# please activate the required conda environment
conda activate my_environment
cd my_folder
# the following script needs to contain the workflow
python xyz.py
```

The `LOBSTER_CMD` now needs an additional export of the number of threads.

```yaml
VASP_CMD: <<VASP_CMD>>
LOBSTER_CMD: OMP_NUM_THREADS=48 <<LOBSTER_CMD>>
```


#### Jobflow-remote
Please refer first to the general documentation of jobflow-remote: [https://matgenix.github.io/jobflow-remote/](https://matgenix.github.io/jobflow-remote/).

```py
from atomate2.vasp.flows.lobster import VaspLobsterMaker
from pymatgen.core.structure import Structure
from jobflow_remote import submit_flow, set_run_config
from atomate2.vasp.powerups import update_user_incar_settings

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

lobster = VaspLobsterMaker().make(structure)

resources = {"nodes": 3, "partition": "micro", "time": "00:55:00", "ntasks": 144}

resources_lobster = {"nodes": 1, "partition": "micro", "time": "02:55:00", "ntasks": 48}
lobster = set_run_config(lobster, name_filter="lobster", resources=resources_lobster)

lobster = update_user_incar_settings(lobster, {"NPAR": 4})
submit_flow(lobster, worker="my_worker", resources=resources, project="my_project")
```

The `LOBSTER_CMD` also needs an export of the threads.

```yaml
VASP_CMD: <<VASP_CMD>>
LOBSTER_CMD: OMP_NUM_THREADS=48 <<LOBSTER_CMD>>
```



#### Fireworks
Please first refer to the general documentation on running atomate2 workflows with fireworks: [https://materialsproject.github.io/atomate2/user/fireworks.html](https://materialsproject.github.io/atomate2/user/fireworks.html)

Specifically, you might want to change the `_fworker` for the LOBSTER runs and define a separate `lobster` worker within FireWorks:

```py
from fireworks import LaunchPad
from jobflow.managers.fireworks import flow_to_workflow
from pymatgen.core.structure import Structure

from atomate2.vasp.flows.lobster import VaspLobsterMaker
from atomate2.vasp.powerups import update_user_incar_settings

structure = Structure(
    lattice=[[0, 2.13, 2.13], [2.13, 0, 2.13], [2.13, 2.13, 0]],
    species=["Mg", "O"],
    coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
)

lobster = VaspLobsterMaker().make(structure)
lobster = update_user_incar_settings(lobster, {"NPAR": 4})

# update the fireworker of the Lobster jobs
for job, _ in lobster.iterflow():
    config = {"manager_config": {"_fworker": "worker"}}
    if "get_lobster" in job.name:
        config["response_manager_config"] = {"_fworker": "lobster"}
    job.update_config(config)

# convert the flow to a fireworks WorkFlow object
wf = flow_to_workflow(lobster)

# submit the workflow to the FireWorks launchpad
lpad = LaunchPad.auto_load()
lpad.add_wf(wf)
```


The `LOBSTER_CMD` can now be adapted to not include the number of threads:

```yaml
VASP_CMD: <<VASP_CMD>>
LOBSTER_CMD: <<LOBSTER_CMD>>
```

#### Analyzing outputs

Outputs from the automatic analysis with LobsterPy can easily be extracted from the database and also plotted:

```py
from jobflow import SETTINGS
from pymatgen.electronic_structure.cohp import Cohp
from pymatgen.electronic_structure.plotter import CohpPlotter

store = SETTINGS.JOB_STORE
store.connect()

result = store.query_one(
    {"name": "lobster_run_0"},
    properties=[
        "output.lobsterpy_data.cohp_plot_data",
        "output.lobsterpy_data_cation_anion.cohp_plot_data",
    ],
    load=True,
)

for number, (key, cohp) in enumerate(
    result["output"]["lobsterpy_data"]["cohp_plot_data"]["data"].items()
):
    plotter = CohpPlotter()
    cohp = Cohp.from_dict(cohp)
    plotter.add_cohp(key, cohp)
    plotter.save_plot(f"plots_all_bonds{number}.pdf")

for number, (key, cohp) in enumerate(
    result["output"]["lobsterpy_data_cation_anion"]["cohp_plot_data"]["data"].items()
):
    plotter = CohpPlotter()
    cohp = Cohp.from_dict(cohp)
    plotter.add_cohp(key, cohp)
    plotter.save_plot(f"plots_cation_anion_bonds{number}.pdf")
```


(modifying_input_sets)=
Modifying input sets
--------------------

The inputs for a calculation can be modified in several ways. Every VASP job
takes a {obj}`.VaspInputGenerator` as an argument (`input_set_generator`). One
option is to specify an alternative input set generator:

```py
from atomate2.vasp.sets.core import StaticSetGenerator
from atomate2.vasp.jobs.core import StaticMaker

# create a custom input generator set with a larger ENCUT
my_custom_set = StaticSetGenerator(user_incar_settings={"ENCUT": 800})

# initialise the static maker to use the custom input set generator
static_maker = StaticMaker(input_set_generator=my_custom_set)

# create a job using the customised maker
static_job = static_maker.make(structure)
```

The second approach is to edit the job after it has been made. All VASP jobs have a
`maker` attribute containing a *copy* of the `Maker` that made them. Updating
the `input_set_generator` attribute maker will update the input set that gets
written:

```py
static_job.maker.input_set_generator.user_incar_settings["LOPTICS"] = True
```

To update *k*-points, use the `user_kpoints_settings` keyword argument of an input set generator.
You can supply either a `pymatgen.io.vasp.inputs.Kpoints` object, or a `dict` containing certain [keys](https://github.com/materialsproject/pymatgen/blob/b54ac3e65e46b876de40402e8da59f551fb7d005/src/pymatgen/io/vasp/sets.py#L812).
We generally recommend the former approach unless the user is familiar with the specific style of *k*-point updates used by `pymatgen`.
For example, to use just the $\Gamma$ point:

```py
from pymatgen.io.vasp.inputs import Kpoints
from atomate2.vasp.sets.core import StaticSetGenerator
from atomate2.vasp.jobs.core import StaticMaker

custom_gamma_only_set = StaticSetGenerator(user_kpoints_settings=Kpoints())
gamma_only_static_maker = StaticMaker(input_set_generator=custom_gamma_only_set)
```

For those who are more familiar with manual *k*-point generation, you can use a VASP-style KPOINTS file or string to set the *k*-points as well:
```py
kpoints = Kpoints.from_str("Regular mesh\n0\nMonkhorst-pack\n5 5 5")
custom_static_set = StaticSetGenerator(user_kpoints_settings=kpoints)
```

Finally, sometimes you have a workflow containing many VASP jobs. In this case it can be
tedious to update the input sets for each job individually. Atomate2 provides helper
functions called "powerups" that can apply settings updates to all VASP jobs in a flow.
These powerups also contain filters for the name of the job and the maker used to
generate them. These functions will apply updates *only* to VASP jobs, including those
created dynamically - all other jobs in a flow will not be modified.

```py
from atomate2.vasp.powerups import update_user_incar_settings
from atomate2.vasp.flows.elastic import ElasticMaker
from atomate2.vasp.flows.core import DoubleRelaxMaker
from atomate2.vasp.jobs.elastic import ElasticRelaxMaker

# make a flow to calculate the elastic constants
elastic_flow = ElasticMaker().make(structure)

# update the ENCUT of all VASP jobs in the flow
new_flow = update_user_incar_settings(elastic_flow, {"ENCUT": 200})

# only update VASP jobs which have "deformation" in the job name.
new_flow = update_user_incar_settings(
    elastic_flow, {"ENCUT": 200}, name_filter="deformation"
)

# only update VASP jobs which were generated by an ElasticRelaxMaker
new_flow = update_user_incar_settings(
    elastic_flow, {"ENCUT": 200}, class_filter=ElasticRelaxMaker
)

# powerups can also be applied directly to a Maker. This can be useful for makers
# that produce flows, as it allows you to update all nested makers. E.g.
relax_maker = DoubleRelaxMaker()
new_maker = update_user_incar_settings(relax_maker, {"ENCUT": 200})
flow = new_maker.make(structure)  # this flow will reflect the updated ENCUT value
```

```{note}
Powerups return a copy of the original flow or Maker and do not modify it in place.
```

In addition to the ability to change INCAR parameters on-the-fly, the
{obj}`.VaspInputGenerator`, `Maker` object, and "powerups" allow for the manual
modification of several additional VASP settings, such as the k-points
(`user_kpoints_settings`) and choice of pseudopotentials (`user_potcar_settings`).

If a greater degree of flexibility is needed, the user can define a default set of input
arguments (`config_dict`) that can be provided to the {obj}`.VaspInputGenerator`.
By default, the {obj}`.VaspInputGenerator` uses a base set of VASP input parameters (`atomate2.vasp.sets.base._BASE_VASP_SET`), which each `Maker` is built upon. If desired, the user can
define a custom `.yaml` file that contains a different base set of VASP settings to use.
An example of how this can be done is shown below for a representative static
calculation.

```
from atomate2.vasp.sets.core import StaticSetGenerator
from atomate2.vasp.jobs.core import StaticMaker
from atomate2.vasp.jobs.base import VaspInputGenerator
from monty.serialization import loadfn

# read in a custom config file
user_config_dict = loadfn("/path/to/my/CustomVaspSet.yaml")

# create a custom static set generator with user-defined defaults. Also change the
# NELMIN parameter to 6 (for demonstration purposes)
my_custom_set = StaticSetGenerator(
    user_incar_settings={"NELMIN": 6},
    config_dict=user_config_dict,
)

# initialise the static maker to use the custom input set generator
static_maker = StaticMaker(input_set_generator=my_custom_set)

# create a job using the customised maker
static_job = static_maker.make(structure)
```

(connecting_vasp_jobs)=
Chaining workflows
------------------

All VASP workflows are constructed using the `Maker.make()` function. The arguments
for this function always include:

- `structure`: A pymatgen structure.
- `prev_dir`: A previous VASP directory to copy output files from.

There are two options when chaining workflows:

1. Use only the structure from the previous calculation. This can be achieved by only
   setting the `structure` argument.
2. Use the structure and additional outputs from a previous calculation. By default,
   these outputs include INCAR settings, the band gap (used to automatically
   set KSPACING), and the magnetic moments. Some workflows will also use other outputs.
   For example, the Band Structure workflow will copy the CHGCAR file (charge
   density) from the previous calculation. This can be achieved by setting both the
   `structure` and `prev_dir` arguments.

These two examples are illustrated in the code below, where we chain a relaxation
calculation and a static calculation.

```py
from jobflow import Flow
from atomate2.vasp.jobs.core import RelaxMaker, StaticMaker
from pymatgen.core.structure import Structure

si_structure = Structure.from_file("Si.cif")

# create a relax job
relax_job = RelaxMaker().make(structure=si_structure)

# create a static job that will use only the structure from the relaxation
static_job = StaticMaker().make(structure=relax_job.output.structure)

# create a static job that will use additional outputs from the relaxation
static_job = StaticMaker().make(
    structure=relax_job.output.structure, prev_dir=relax_job.output.dir_name
)

# create a flow including the two jobs and set the output to be that of the static
my_flow = Flow([relax_job, static_job], output=static_job.output)
```
