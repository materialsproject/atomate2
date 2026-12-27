"""Soft-mode following with VibroML: remove dynamical instabilities of a structure.

Each iteration computes the phonons of the current structure, analyses them with
VibroML, displaces the structure along its softest modes (in supercells commensurate
with their q-points), relaxes the distorted structures and continues with the lowest
in energy, until the structure is dynamically stable, no distortion lowers the
energy, or the iteration limit is reached.
"""

from __future__ import annotations

import logging
from abc import ABC
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jobflow import Flow, Maker, OnMissing, Response, job
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.util.due import Doi, due

from atomate2.common.jobs.vibroml import (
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
            phonons = self.phonon_maker.make(structure)
            jobs.append(phonons)
            phonon_doc = phonons.output
        stability = analyze_phonon_stability(phonon_doc, threshold=self.threshold)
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
    ) -> list[SoftModeCandidate]:
        """Status of each relaxed candidate relative to the reference energy.

        Each relaxed structure is also classified against the pristine (initial)
        structure (a label, which does not change its status).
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
                geometry = classify_structure(atoms, pristine_atoms)
                if flags["steric_clash"]:
                    status, reason = "excluded", "steric_clash"
                elif flags["incoherent"]:
                    status, reason = "excluded", "incoherent"
                elif change < -self.max_energy_drop:
                    status, reason = "excluded", "energy_drop"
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
            _primitive_standard(best_structure),
            record["iteration"] + 1,
            [*history, record],
            initial_structure,
            initial_energy,
            records[best].energy_per_atom,
        )
        return Response(replace=next_iteration)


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


def _primitive_standard(structure: Structure) -> Structure:
    """Reduce a followed structure to its standard primitive cell, as VibroML.

    VibroML does this before the phonons of the next iteration.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    return SpacegroupAnalyzer(structure).get_primitive_standard_structure()
