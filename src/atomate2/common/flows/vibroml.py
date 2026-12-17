"""Soft-mode following with VibroML: remove dynamical instabilities of a structure.

Each iteration computes the phonons of the current structure, analyses them with
VibroML, displaces the structure along its softest modes (in supercells commensurate
with their q-points), relaxes the distorted structures and continues with the lowest
in energy, until the structure is dynamically stable, no distortion lowers the
energy, or the iteration limit is reached.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jobflow import Flow, Maker, OnMissing, Response, job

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


@dataclass
class BaseSoftModeFollowingMaker(Maker, ABC):
    """
    Maker for soft-mode following with VibroML.

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: BasePhononMaker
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
        Treat structures as 2D slabs with vacuum along the third cell vector.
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

    def _iteration(
        self,
        structure: Structure,
        iteration: int,
        history: list[dict],
        initial_structure: Structure,
        initial_energy: float | None,
        current_energy: float | None,
    ) -> Flow:
        phonons = self.phonon_maker.make(structure)
        stability = analyze_phonon_stability(
            phonons.output, threshold=self.threshold, slab=self.slab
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
            [phonons, stability, step], step.output, name=f"{self.name} {iteration}"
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
        """Stop, or distort the structure along its soft modes and relax."""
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
            record.model_dump(),
            history,
            initial_structure,
            initial_energy,
        )
        # failed relaxations give missing energies, recorded as 'failed'
        select.config.on_missing_references = OnMissing.NONE
        return Response(replace=Flow([candidates, relaxations, select], select.output))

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
        if initial_energy is None:
            initial_energy = reference
        records, best = [], None
        for i, (candidate, energy) in enumerate(
            zip(candidates, relaxations["energies_per_atom"], strict=True)
        ):
            change = None if energy is None or reference is None else energy - reference
            if change is None:
                status = "failed"
            elif change < -self.max_energy_drop:
                status = "excluded"
            elif change < -self.energy_tolerance:
                status = "lower"
                if best is None or energy < relaxations["energies_per_atom"][best]:
                    best = i
            else:
                status = "not_lower"
            records.append(
                SoftModeCandidate(
                    **{k: v for k, v in candidate.items() if k != "structure"},
                    energy_per_atom=energy,
                    energy_change=change,
                    status=status,
                )
            )
        record = SoftModeIteration(
            **{
                **record,
                "candidates": records,
                "selected_candidate": best,
                "reference_energy_per_atom": reference,
            }
        ).model_dump()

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
            relaxations["structures"][best],
            record["iteration"] + 1,
            [*history, record],
            initial_structure,
            initial_energy,
            relaxations["energies_per_atom"][best],
        )
        return Response(replace=next_iteration)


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
