"""Soft-mode following with VibroML: remove dynamical instabilities of a structure.

Each iteration computes the phonons of the current structure, analyses them with
VibroML, displaces the structure along its softest modes (in supercells commensurate
with their q-points), relaxes the distorted structures and continues with the lowest
in energy, until the structure is dynamically stable, no distortion lowers the
energy, or the iteration limit is reached.

The MD stability flow runs VibroML's MD protocol (NVT heating, NPT equilibration,
NPT production) and gives its stability verdict.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from jobflow import Flow, Maker, OnMissing, Response, job
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.util.due import Doi, due

from atomate2.common.jobs.vibroml import (
    analyze_md_stability,
    analyze_phonon_stability,
    generate_soft_mode_structures,
    run_soft_mode_relaxations,
)
from atomate2.common.schemas.vibroml import (
    PhononStabilityDoc,
    SoftModeCandidate,
    SoftModeFollowingDoc,
    SoftModeIteration,
)

if TYPE_CHECKING:
    from pymatgen.core import Structure

    from atomate2.common.flows.phonons import BasePhononMaker
    from atomate2.common.schemas.phonons import PhononBSDOSDoc

logger = logging.getLogger(__name__)


@due.dcite(Doi("10.48550/arXiv.2604.27685"), description="VibroML")
@dataclass
class BaseSoftModeFollowingMaker(Maker, ABC):
    """
    Maker for soft-mode following with VibroML.

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: .BasePhononMaker
        Maker of the phonon calculation of each structure. It must store the force
        constants (``store_force_constants=True``).
    relax_maker: Maker
        Maker of the relaxation of the distorted structures and of the undistorted
        reference. Its output must provide ``output.energy_per_atom`` and
        ``output.structure``. The energy surface along soft modes is very flat, so
        the relaxations must be tightly converged (for ASE relaxers, BFGS is more
        reliable here than FIRE).
    threshold: float
        Frequency below which a mode counts as soft, in THz.
    amplitudes: tuple[float, ...]
        Largest atomic displacement of the initial distortions, in Angstrom.
    max_soft_modes: int
        Number of soft modes followed per iteration, softest first.
    max_iterations: int
        Maximum number of distortion steps.
    max_atoms: int | None
        Soft modes whose commensurate supercell has more atoms are not followed.
    energy_tolerance: float
        A distortion is followed only if it lowers the energy by more than this,
        in eV/atom.
    max_energy_drop: float
        Relaxed distortions more than this below the reference (eV/atom) are
        excluded as likely decomposition.
    slab: bool
        Treat structures as 2D slabs with vacuum along the third cell vector
        (perpendicular to the first two): 2D q-mesh and band path, phonon and
        distortion supercells repeated in-plane only (the phonon supercell is
        diagonal, each in-plane vector repeated to at least the phonon maker's
        ``min_length``). The relax makers must keep the vacuum axis fixed
        themselves (see the force-field ``from_force_field_name(slab=True)``).
    """

    name: str = "soft mode following"
    phonon_maker: BasePhononMaker = None
    relax_maker: Maker = None
    threshold: float = -0.1
    amplitudes: tuple[float, ...] = (0.1, 0.3)
    max_soft_modes: int = 2
    max_iterations: int = 3
    max_atoms: int | None = 200
    energy_tolerance: float = 1e-3
    max_energy_drop: float = 0.5
    slab: bool = False

    def make(self, structure: Structure) -> Flow:
        """Make the soft-mode following flow.

        Parameters
        ----------
        structure: Structure
            The structure to stabilise; it should be relaxed with the settings of
            ``phonon_maker``.

        Returns
        -------
        Flow
            The flow; its output is a SoftModeFollowingDoc.
        """
        return self._iteration(structure, 1, [], structure, None, None)

    def make_from_phonon_doc(self, phonon_doc: PhononBSDOSDoc) -> Flow:
        """Make the flow from an existing phonon calculation.

        The first iteration analyses ``phonon_doc`` instead of computing the
        phonons; later iterations use ``phonon_maker``.

        Parameters
        ----------
        phonon_doc: PhononBSDOSDoc
            Output of a phonon workflow run with ``store_force_constants=True``
            (or a reference to it, e.g. ``phonon_flow.output``). Its structure is
            the structure to stabilise; it should be relaxed with the settings of
            ``phonon_maker``.

        Returns
        -------
        Flow
            The flow; its output is a SoftModeFollowingDoc.
        """
        return self._iteration(
            phonon_doc.structure, 1, [], phonon_doc.structure, None, None, phonon_doc
        )

    def _iteration(
        self,
        structure: Structure,
        iteration: int,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
        current_energy: float | None,
        phonon_doc: PhononBSDOSDoc | None = None,
    ) -> Flow:
        jobs = []
        if phonon_doc is None:
            supercell_matrix = (
                _slab_supercell_matrix(structure, self.phonon_maker.min_length or 20.0)
                if self.slab
                else None
            )
            phonons = self.phonon_maker.make(
                structure, supercell_matrix=supercell_matrix
            )
            jobs.append(phonons)
            phonon_doc = phonons.output
        stability = analyze_phonon_stability(
            phonon_doc, threshold=self.threshold, slab=self.slab
        )
        step = self.follow(
            stability.output,
            iteration,
            history,
            initial_structure,
            initial_energy,
            current_energy,
        )
        return Flow(
            [*jobs, stability, step], step.output, name=f"{self.name} {iteration}"
        )

    @job
    def follow(
        self,
        stability_doc: PhononStabilityDoc,
        iteration: int,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
        current_energy: float | None,
    ) -> Response | SoftModeFollowingDoc:
        """Stop, or search for lower-energy distortions along the soft modes."""
        record = SoftModeIteration(
            iteration=iteration,
            structure=stability_doc.structure,
            is_dynamically_stable=stability_doc.is_dynamically_stable,
            soft_modes=stability_doc.soft_modes,
        )
        if stability_doc.is_dynamically_stable:
            reason = "stable"
        elif not stability_doc.soft_modes:
            reason = "no_candidates"
        elif iteration > self.max_iterations:
            reason = "max_iterations"
        else:
            reason = None
        if reason is not None:
            return _finish(
                [*history, record.model_dump()],
                stability_doc,
                reason,
                initial_structure,
                initial_energy,
                current_energy,
            )
        search = self._search(
            stability_doc,
            record.model_dump(),
            history,
            initial_structure,
            initial_energy,
        )
        return Response(replace=search)

    def _search(
        self,
        stability_doc: PhononStabilityDoc,
        record: dict,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
    ) -> Flow:
        """Displace along the softest modes at fixed amplitudes and relax."""
        candidates = generate_soft_mode_structures(
            stability_doc,
            amplitudes=self.amplitudes,
            max_soft_modes=self.max_soft_modes,
            max_atoms=self.max_atoms,
        )
        relaxations = run_soft_mode_relaxations(
            candidates.output, stability_doc.structure, self.relax_maker
        )
        select = self.select(
            candidates.output,
            relaxations.output,
            stability_doc,
            record,
            history,
            initial_structure,
            initial_energy,
        )
        # failed relaxations give missing energies, recorded as 'failed'
        select.config.on_missing_references = OnMissing.NONE
        return Flow([candidates, relaxations, select], select.output)

    @job
    def select(
        self,
        candidates: list[dict],
        relaxations: dict,
        stability_doc: PhononStabilityDoc,
        record: dict,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
    ) -> Response | SoftModeFollowingDoc:
        """Record the relaxed distortions and continue with the lowest in energy."""
        reference = relaxations["reference_energy_per_atom"]
        records = self._classify(candidates, relaxations, reference, initial_structure)
        best = _lowest(records)
        return self._conclude(
            records,
            best,
            None if best is None else relaxations["structures"][best],
            record,
            stability_doc,
            history,
            initial_structure,
            initial_energy,
            reference,
        )

    def _classify(
        self,
        candidates: list[dict],
        relaxations: dict,
        reference: float | None,
        pristine: Structure,
        exclude_decomposed: bool = False,
    ) -> list[SoftModeCandidate]:
        """Status of each relaxed candidate relative to the reference energy.

        Each relaxed structure is also classified against the pristine (initial)
        structure; decomposed structures are excluded only if
        ``exclude_decomposed``.
        """
        from vibroml.api import classify_structure, structure_flags

        pristine_atoms = AseAtomsAdaptor.get_atoms(pristine)

        records = []
        for candidate, energy, structure in zip(
            candidates,
            relaxations["energies_per_atom"],
            relaxations["structures"],
            strict=True,
        ):
            change = None if energy is None or reference is None else energy - reference
            reason = None
            geometry = {"structure_class": None, "reasons": None}
            if change is None:
                status = "failed"
            else:
                atoms = AseAtomsAdaptor.get_atoms(structure)
                flags = structure_flags(atoms)
                geometry = classify_structure(atoms, pristine_atoms, slab=self.slab)
                if flags["steric_clash"]:
                    status, reason = "excluded", "steric_clash"
                elif flags["incoherent"]:
                    status, reason = "excluded", "incoherent"
                elif change < -self.max_energy_drop:
                    status, reason = "excluded", "energy_drop"
                elif exclude_decomposed and geometry["structure_class"] == "decomposed":
                    status, reason = "excluded", "decomposed"
                elif change < -self.energy_tolerance:
                    status = "lower"
                else:
                    status = "not_lower"
            records.append(
                SoftModeCandidate(
                    **{k: v for k, v in candidate.items() if k != "structure"},
                    energy_per_atom=energy,
                    energy_change=change,
                    status=status,
                    exclusion_reason=reason,
                    structure_class=geometry["structure_class"],
                    structure_class_reasons=geometry["reasons"] or None,
                )
            )
        return records

    def _conclude(
        self,
        records: list[SoftModeCandidate],
        best: int | None,
        best_structure: Structure | None,
        record: dict,
        stability_doc: PhononStabilityDoc,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
        reference: float | None,
    ) -> Response | SoftModeFollowingDoc:
        """Continue with the best candidate, or stop if none lowers the energy."""
        if initial_energy is None:
            initial_energy = reference
        record = SoftModeIteration(
            **{
                **record,
                "candidates": records,
                "selected_candidate": best,
                "reference_energy_per_atom": reference,
            }
        ).model_dump()
        if best is not None and records[best].structure_class == "decomposed":
            logger.warning(
                "Iteration %d: the structure followed is decomposed relative to the "
                "initial structure (%s); the next iterations start from it.",
                record["iteration"],
                "; ".join(records[best].structure_class_reasons or []),
            )
        if best is None:
            return _finish(
                [*history, record],
                stability_doc,
                "no_lower_energy_distortion",
                initial_structure,
                initial_energy,
                reference,
            )
        next_iteration = self._iteration(
            _primitive_standard(best_structure, self.slab),
            record["iteration"] + 1,
            [*history, record],
            initial_structure,
            initial_energy,
            records[best].energy_per_atom,
        )
        return Response(replace=next_iteration)


@due.dcite(Doi("10.48550/arXiv.2604.27685"), description="VibroML")
@dataclass
class BaseGASoftModeMaker(BaseSoftModeFollowingMaker):
    """
    Maker for a genetic-algorithm search along soft modes with VibroML.

    As :obj:`.BaseSoftModeFollowingMaker`, but in each iteration the distortions
    are optimised by VibroML's genetic algorithm. An individual is a displacement
    along the softest mode whose commensurate supercell has at most ``max_atoms``
    atoms (scaled by ``displacement_scale``; eigenvectors in VibroML's units), an
    admixture of the next soft mode (``mode2_ratio``), a cell transformation and a
    supercell. As in VibroML, from the second iteration on a mutation (probability
    ``mutation_rate``) can also replace the second mode by any mode below the
    threshold at a high-symmetry point (``soft_bands``), recorded in the
    individual's ``replaced_mode``; this changes how the atoms are displaced, not the
    supercell. Its fitness is the relaxed energy per atom; failed and excluded
    individuals have none. Each generation is relaxed in parallel; after
    ``generations`` generations the lowest-energy candidate of all of them is
    followed. Defaults are VibroML's.

    Parameters
    ----------
    population_size: int
        Size of the first generation: the starting grid, filled with random
        individuals up to this size (the grid is always used in full).
    num_offspring: int
        Size of the later generations.
    generations: int
        Generations per iteration.
    mutation_rate: float
        Mutation probability of each individual.
    displacement_scale_bounds, mode2_ratio_bounds: tuple[float, float]
        Bounds of the mode amplitudes.
    cell_scale_bounds: tuple[float, float]
        Bounds of the relative change of a, b, c.
    cell_angle_bounds: tuple[float, float]
        Bounds of the change of alpha, beta, gamma (degrees).
    initial_displacement_scales, initial_cell_scales, initial_mode2_ratios:
        Grid of the first generation (the rest is random).
    seed: int | None
        Seed of the genetic algorithm, for reproducible searches.
    exclude_decomposed: bool
        Exclude relaxed structures classified as decomposed against the initial
        structure (as VibroML's ``--exclude_decomposed_structures``). By default
        they are only labelled (``structure_class``).
    """

    name: str = "GA soft mode search"
    population_size: int = 100
    num_offspring: int = 50
    generations: int = 3
    mutation_rate: float = 0.2
    displacement_scale_bounds: tuple[float, float] = (0.0, 10.0)
    mode2_ratio_bounds: tuple[float, float] = (-1.5, 1.5)
    cell_scale_bounds: tuple[float, float] = (-0.5, 0.5)
    cell_angle_bounds: tuple[float, float] = (-45.0, 45.0)
    initial_displacement_scales: tuple[float, ...] = (0.25, 1.0, 4.0)
    initial_cell_scales: tuple[float, ...] = (-0.07, 0.0, 0.07)
    initial_mode2_ratios: tuple[float, ...] = (-0.25, 0.0, 0.25)
    seed: int | None = None
    exclude_decomposed: bool = False

    def _search(
        self,
        stability_doc: PhononStabilityDoc,
        record: dict,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
    ) -> Flow:
        """Run the GA generations of this iteration."""
        first = self.ga_generation(
            stability_doc, 1, None, [], None, None, record, history,
            initial_structure, initial_energy,
        )  # fmt: skip
        return Flow([first], first.output)

    def _ga_settings(self) -> dict:
        return {
            "population_size": self.population_size,
            "num_offspring": self.num_offspring,
            "mutation_rate": self.mutation_rate,
            "displacement_scale_bounds": self.displacement_scale_bounds,
            "mode2_ratio_bounds": self.mode2_ratio_bounds,
            "cell_scale_bounds": self.cell_scale_bounds,
            "cell_angle_bounds": self.cell_angle_bounds,
            "initial_displacement_scales": self.initial_displacement_scales,
            "initial_cell_scales": self.initial_cell_scales,
            "initial_mode2_ratios": self.initial_mode2_ratios,
        }

    def _ga_modes(self, stability_doc: PhononStabilityDoc) -> list:
        """Return the modes the GA combines, as in VibroML.

        The softest mode whose commensurate supercell fits ``max_atoms``, then the
        next soft mode.
        """
        modes = stability_doc.soft_modes
        natoms = len(stability_doc.structure)
        for i, mode in enumerate(modes):
            if self.max_atoms is None or natoms * np.prod(mode.supercell) <= (
                self.max_atoms
            ):
                return modes[i : i + 2]
        return modes[:2]

    def _ga_pool(self, stability_doc: PhononStabilityDoc, iteration: int) -> list:
        """Return the modes that can replace the second mode, as in VibroML.

        All modes below the threshold at the high-symmetry points; none in the
        first iteration.
        """
        if iteration == 1:
            return []
        return [
            {
                "label": m.label,
                "q_point": m.q_point,
                "band_index": m.band_index,
                "frequency_thz": m.frequency,
                "eigenvector": m.eigenvector,
            }
            for m in stability_doc.soft_bands or []
        ]

    @job
    def ga_generation(
        self,
        stability_doc: PhononStabilityDoc,
        generation: int,
        scored: list | None,
        records: list[dict],
        best: dict | None,
        reference: float | None,
        record: dict,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
    ) -> Response:
        """Create one generation of distorted structures and relax them."""
        from vibroml.api import (
            ga_initial_population,
            ga_next_generation,
            ga_structure,
            ga_supercells,
        )

        modes = self._ga_modes(stability_doc)
        primitive = AseAtomsAdaptor.get_atoms(stability_doc.structure)
        supercells = ga_supercells(
            modes[0].q_point, len(primitive), self.max_atoms, self.slab
        )
        seed = (
            None
            if self.seed is None
            else self.seed + 1000 * record["iteration"] + generation
        )
        pool = self._ga_pool(stability_doc, record["iteration"])
        if generation == 1:
            individuals = ga_initial_population(
                supercells, self._ga_settings(), seed, pool
            )
        else:
            individuals = ga_next_generation(
                scored, supercells, self._ga_settings(), seed, pool
            )
        vibroml_modes = [
            {"eigenvector": m.eigenvector, "q_point": m.q_point} for m in modes
        ]
        candidates = []
        for individual in individuals:
            atoms = ga_structure(primitive, vibroml_modes, individual, self.slab, pool)
            if atoms is None:  # unphysical cell transformation
                continue
            candidates.append(
                {
                    "structure": AseAtomsAdaptor.get_structure(atoms),
                    "label": modes[0].label,
                    "q_point": modes[0].q_point,
                    "band_index": modes[0].band_index,
                    "frequency": modes[0].frequency,
                    "supercell": individual["supercell"],
                    "generation": generation,
                    "ga_parameters": individual,
                }
            )
        relaxations = run_soft_mode_relaxations(
            candidates,
            stability_doc.structure if reference is None else None,
            self.relax_maker,
        )
        select = self.ga_select(
            candidates, relaxations.output, stability_doc, generation, records,
            best, reference, record, history, initial_structure, initial_energy,
        )  # fmt: skip
        select.config.on_missing_references = OnMissing.NONE
        return Response(replace=Flow([relaxations, select], select.output))

    @job
    def ga_select(
        self,
        candidates: list[dict],
        relaxations: dict,
        stability_doc: PhononStabilityDoc,
        generation: int,
        records: list[dict],
        best: dict | None,
        reference: float | None,
        record: dict,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
    ) -> Response | SoftModeFollowingDoc:
        """Score a generation; evolve the next one or conclude the iteration."""
        if reference is None:
            reference = relaxations["reference_energy_per_atom"]
        new = self._classify(
            candidates,
            relaxations,
            reference,
            initial_structure,
            self.exclude_decomposed,
        )
        offset = len(records)
        records = records + [r.model_dump() for r in new]
        gen_best = _lowest(new)
        if gen_best is not None and (
            best is None or new[gen_best].energy_per_atom < best["energy"]
        ):
            best = {
                "index": offset + gen_best,
                "energy": new[gen_best].energy_per_atom,
                "structure": relaxations["structures"][gen_best],
            }
        if generation < self.generations:
            scored = [
                (
                    c["ga_parameters"],
                    r.energy_per_atom if r.status in ("lower", "not_lower") else None,
                )
                for c, r in zip(candidates, new, strict=True)
            ]
            following = self.ga_generation(
                stability_doc, generation + 1, scored, records, best, reference,
                record, history, initial_structure, initial_energy,
            )  # fmt: skip
            return Response(replace=Flow([following], following.output))
        return self._conclude(
            [SoftModeCandidate.model_validate(r) for r in records],
            None if best is None else best["index"],
            None if best is None else best["structure"],
            record,
            stability_doc,
            history,
            initial_structure,
            initial_energy,
            reference,
        )


def _lowest(records: list[SoftModeCandidate]) -> int | None:
    """Index of the lowest-energy candidate with status 'lower'."""
    lower = [i for i, r in enumerate(records) if r.status == "lower"]
    return min(lower, key=lambda i: records[i].energy_per_atom) if lower else None


def _finish(
    history: list[dict],
    stability_doc: PhononStabilityDoc,
    reason: str,
    initial_structure: Structure,
    initial_energy: float | None,
    final_energy: float | None,
) -> SoftModeFollowingDoc:
    """Assemble the output document."""
    change = None
    if initial_energy is not None and final_energy is not None:
        change = final_energy - initial_energy
    return SoftModeFollowingDoc.from_structure(
        meta_structure=stability_doc.structure,
        structure=stability_doc.structure,
        initial_structure=initial_structure,
        is_dynamically_stable=stability_doc.is_dynamically_stable,
        stop_reason=reason,
        energy_change_per_atom=change,
        iterations=[SoftModeIteration.model_validate(h) for h in history],
        final_stability=stability_doc,
    )


@due.dcite(Doi("10.48550/arXiv.2604.27685"), description="VibroML")
@dataclass
class BaseMDStabilityMaker(Maker, ABC):
    """
    Maker for VibroML's MD stability analysis.

    As VibroML's ``--method md_stability``: the structure is repeated into a
    supercell with Maxwell-Boltzmann velocities at 10 K and run in three stages with
    a 1 fs time step: NVT (Berendsen thermostat, 50 fs) heating linearly from 1 K to
    ``temperature`` over 70% of the stage and holding it; NPT equilibration; and NPT
    production (ASE NPT, Nose-Hoover thermostat 50 fs, Parrinello-Rahman barostat
    with ``pfactor`` 75 fs^2). The equilibration takes ``equilibration_fraction`` of
    ``time``, split equally between the NVT and NPT stages. The production
    trajectory (about 1000 frames) gives the verdict: STABLE or UNSTABLE from the
    RMSD, the volume fluctuations, the RDF and the space group of the averaged
    structure (see :obj:`.analyze_md_stability`).

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    supercell_matrix: tuple[int, int, int]
        Diagonal of the MD supercell matrix.
    temperature: float
        Temperature (K).
    pressure: float
        Pressure (GPa).
    time: float
        Total simulated time (ps).
    equilibration_fraction: float
        Fraction of ``time`` used for equilibration.
    slab: bool
        2D slab with vacuum along the third cell vector: the barostat does not act
        along it.
    rmsd_threshold, volume_threshold, rdf_threshold: float
        Thresholds of the verdict (A, %, correlation).
    seed: int | None
        Seed of the initial velocities.
    """

    name: str = "MD stability"
    supercell_matrix: tuple[int, int, int] = (2, 2, 2)
    temperature: float = 300.0
    pressure: float = 0.0
    time: float = 10.0
    equilibration_fraction: float = 0.2
    slab: bool = False
    rmsd_threshold: float = 1.0
    volume_threshold: float = 6.0
    rdf_threshold: float = 0.5
    seed: int | None = None

    def make(self, structure: Structure) -> Flow:
        """Make the MD stability flow.

        Parameters
        ----------
        structure: Structure
            The structure to test, relaxed with the same method as the MD.

        Returns
        -------
        Flow
            The flow; its output is an MDStabilityDoc.
        """
        from ase import units

        time_step = 1.0
        total = self.time * 1000
        equilibration = total * self.equilibration_fraction
        nvt_steps = int(equilibration * 0.5 / time_step)
        npt_steps = int(equilibration * 0.5 / time_step)
        production_steps = int((total - equilibration) / time_step)
        ramp_steps = max(1, int(nvt_steps * 0.7))
        # linear heating from 1 K over ramp_steps, then constant
        heating = np.minimum(
            1.0 + (self.temperature - 1.0) * np.arange(nvt_steps + 1) / ramp_steps,
            self.temperature,
        ).tolist()
        npt_kwargs = {"ttime": 50 * units.fs, "pfactor": 75 * units.fs**2}
        if self.slab:
            npt_kwargs["mask"] = (1, 1, 0)
        stages = [
            ("NVT heating", "nvt", "berendsen", nvt_steps, heating,
             {"taut": 50 * units.fs}, max(1, nvt_steps // 500), False),
            ("NPT equilibration", "npt", "nose-hoover", npt_steps, self.temperature,
             npt_kwargs, max(1, npt_steps // 200), False),
            ("NPT production", "npt", "nose-hoover", production_steps,
             self.temperature, npt_kwargs, max(1, production_steps // 1000), True),
        ]  # fmt: skip

        supercell = _md_supercell(structure, self.supercell_matrix, self.seed)
        jobs, current = [], supercell
        for (
            name,
            ensemble,
            dynamics,
            n_steps,
            temperature,
            kwargs,
            interval,
            store,
        ) in stages:
            md_job = self.md_maker(
                ensemble=ensemble,
                dynamics=dynamics,
                n_steps=n_steps,
                time_step=time_step,
                temperature=temperature,
                pressure=self.pressure * 10,  # kbar
                ase_md_kwargs=dict(kwargs),
                traj_interval=interval,
                store_trajectory="partial" if store else "no",
            ).make(current)
            md_job.name = f"{self.name} {name}"
            jobs.append(md_job)
            current = md_job.output.structure
        analysis = analyze_md_stability(
            jobs[-1].output,
            supercell,
            structure,
            supercell_matrix=list(self.supercell_matrix),
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=time_step,
            traj_interval=stages[-1][6],
            slab=self.slab,
            rmsd_threshold=self.rmsd_threshold,
            volume_threshold=self.volume_threshold,
            rdf_threshold=self.rdf_threshold,
        )
        return Flow([*jobs, analysis], analysis.output, name=self.name)

    @abstractmethod
    def md_maker(self, **kwargs) -> Maker:
        """Return the MD maker of one stage.

        Parameters
        ----------
        **kwargs
            ensemble, dynamics, n_steps, time_step (fs), temperature (K, a number
            or a per-step schedule), pressure (kbar), ase_md_kwargs, traj_interval
            and store_trajectory, as in :obj:`.AseMDMaker`.
        """


def _primitive_standard(structure: Structure, slab: bool) -> Structure:
    """Reduce a followed structure to its standard primitive cell, as VibroML.

    VibroML does this before the phonons of the next iteration. For a slab, the
    structure is kept as it is if the standard cell would not keep the vacuum axis
    as the third lattice vector (same length, perpendicular to the first two).
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    primitive = SpacegroupAnalyzer(structure).get_primitive_standard_structure()
    if slab:
        lattice = primitive.lattice
        keeps_vacuum_axis = (
            abs(lattice.c - structure.lattice.c) < 1e-3
            and abs(lattice.alpha - 90) < 1e-3
            and abs(lattice.beta - 90) < 1e-3
        )
        if not keeps_vacuum_axis:
            logger.warning(
                "The standard primitive cell of the followed slab does not keep "
                "the vacuum axis; continuing with the unreduced structure."
            )
            return structure
    return primitive


def _slab_supercell_matrix(structure: Structure, min_length: float) -> list:
    """Diagonal in-plane supercell matrix of a slab (no repetition along c)."""
    n_a, n_b = (max(1, int(np.ceil(min_length / x))) for x in structure.lattice.abc[:2])
    return [[n_a, 0, 0], [0, n_b, 0], [0, 0, 1]]


def _md_supercell(
    structure: Structure, supercell_matrix: tuple[int, int, int], seed: int | None
) -> Structure:
    """MD supercell with Maxwell-Boltzmann velocities at 10 K, as VibroML."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    atoms = AseAtomsAdaptor.get_atoms(structure * supercell_matrix)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=10.0, rng=np.random.default_rng(seed)
    )
    Stationary(atoms)
    return AseAtomsAdaptor.get_structure(atoms)
