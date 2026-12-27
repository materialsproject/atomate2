"""Schemas for the VibroML dynamical-stability analysis of phonons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from emmet.core.structure import StructureMetadata
from pydantic import BaseModel, Field
from pymatgen.core.structure import Structure

if TYPE_CHECKING:
    from typing import Self


class SpecialPointFrequencies(BaseModel):
    """Phonon frequencies at a high-symmetry point of the primitive cell."""

    q_point: list[float] = Field(
        description="q-point in fractional coordinates of the primitive reciprocal cell"
    )
    frequencies: list[float] = Field(description="Frequencies in THz, ascending")


class SoftMode(BaseModel):
    """The softest phonon mode at a high-symmetry point, below the threshold.

    The eigenvector follows VibroML's displacement convention: atom b of the
    primitive cell in lattice cell R is displaced by Re[e_b exp(2 pi i q.R)].
    """

    label: str = Field(description="High-symmetry point label")
    q_point: list[float] = Field(
        description="q-point in fractional coordinates of the primitive reciprocal cell"
    )
    band_index: int = Field(description="Band index (0-based, ascending frequency)")
    frequency: float = Field(description="Frequency in THz (negative if imaginary)")
    eigenvector_real: list[list[float]] = Field(
        description="Real part of the eigenvector, natoms x 3"
    )
    eigenvector_imag: list[list[float]] = Field(
        description="Imaginary part of the eigenvector, natoms x 3"
    )
    supercell: list[int] = Field(
        description="Smallest diagonal supercell commensurate with the q-point"
    )

    @property
    def eigenvector(self) -> np.ndarray:
        """Complex eigenvector, natoms x 3."""
        return np.array(self.eigenvector_real) + 1j * np.array(self.eigenvector_imag)


class PhononStabilityDoc(StructureMetadata):
    """Dynamical-stability analysis of a phonon calculation with VibroML."""

    structure: Structure | None = Field(
        None, description="Primitive structure on which the phonons are analysed"
    )
    is_dynamically_stable: bool | None = Field(
        None,
        description="True if no frequency on the q-mesh or at the high-symmetry "
        "points is below the threshold",
    )
    threshold: float | None = Field(
        None, description="Frequency below which a mode counts as soft (THz)"
    )
    slab: bool | None = Field(
        None, description="Analysed as a 2D slab (vacuum along the third cell vector)"
    )
    q_mesh: list[int] | None = Field(None, description="q-mesh used for the metrics")
    soft_fraction: float | None = Field(
        None, description="Fraction of modes on the q-mesh that are imaginary"
    )
    i_curv: float | None = Field(
        None, description="Integrated curvature of the imaginary branches (THz^2)"
    )
    omega_inst: float | None = Field(
        None, description="Instability frequency sqrt(I_curv) (THz)"
    )
    min_frequency: float | None = Field(
        None,
        description="Lowest frequency on the q-mesh (THz), excluding the acoustic "
        "modes at Gamma. A Monkhorst-Pack mesh contains Gamma only if all its "
        "dimensions are odd; see min_frequency_special_points for Gamma",
    )
    min_frequency_special_points: float | None = Field(
        None, description="Lowest frequency at the high-symmetry points (THz)"
    )
    special_points: dict[str, SpecialPointFrequencies] | None = Field(
        None, description="Frequencies at the high-symmetry points"
    )
    soft_modes: list[SoftMode] | None = Field(
        None, description="Softest mode of each high-symmetry point below threshold"
    )
    soft_bands: list[SoftMode] | None = Field(
        None,
        description="All modes below threshold at the high-symmetry points, softest "
        "first (pool of the GA's second-mode replacement)",
    )
    vibroml_version: str | None = Field(None, description="VibroML version used")

    @classmethod
    def from_vibroml(
        cls,
        structure: Structure,
        analysis: dict[str, Any],
        threshold: float,
        slab: bool,
        vibroml_version: str | None = None,
    ) -> Self:
        """Build the document from the output of ``vibroml.api.analyze_stability``."""
        metrics = analysis.get("metrics") or {}
        special = {
            label: SpecialPointFrequencies(
                q_point=v["q_point"], frequencies=v["frequencies_thz"]
            )
            for label, v in (analysis.get("special_points") or {}).items()
        }

        def soft_mode(m: dict[str, Any]) -> SoftMode:
            return SoftMode(
                label=m["label"],
                q_point=m["q_point"],
                band_index=m["band_index"],
                frequency=m["frequency_thz"],
                eigenvector_real=np.real(m["eigenvector"]).tolist(),
                eigenvector_imag=np.imag(m["eigenvector"]).tolist(),
                supercell=list(m["supercell"]),
            )

        lowest = [min(v.frequencies) for v in special.values() if v.frequencies]
        min_special = min(lowest) if lowest else None
        # stable if no available minimum is below the threshold; None if none is
        checked = [f for f in (metrics.get("omega_min"), min_special) if f is not None]
        is_stable = all(f >= threshold for f in checked) if checked else None
        q_mesh = metrics.get("q_mesh")
        return cls.from_structure(
            meta_structure=structure,
            structure=structure,
            is_dynamically_stable=is_stable,
            threshold=threshold,
            slab=slab,
            q_mesh=None if q_mesh is None else list(q_mesh),
            soft_fraction=metrics.get("soft_frac"),
            i_curv=metrics.get("i_curv"),
            omega_inst=metrics.get("omega_inst"),
            min_frequency=metrics.get("omega_min"),
            min_frequency_special_points=min_special,
            special_points=special,
            soft_modes=[soft_mode(m) for m in analysis.get("soft_modes") or []],
            soft_bands=[soft_mode(m) for m in analysis.get("soft_bands") or []],
            vibroml_version=vibroml_version,
        )


class SoftModeCandidate(BaseModel):
    """A structure displaced along a soft mode and relaxed."""

    label: str = Field(description="High-symmetry point of the soft mode")
    q_point: list[float] = Field(description="q-point of the soft mode (fractional)")
    band_index: int = Field(description="Band index of the soft mode")
    frequency: float = Field(description="Frequency of the soft mode (THz)")
    amplitude: float | None = Field(
        None,
        description="Largest atomic displacement of the initial distortion (A); "
        "negative for a displacement along -u. None for GA candidates",
    )
    supercell: list[int] = Field(description="Diagonal supercell of the distortion")
    energy_per_atom: float | None = Field(
        None, description="Energy per atom after relaxation (eV/atom)"
    )
    energy_change: float | None = Field(
        None,
        description="Energy per atom relative to the relaxed undistorted structure "
        "(eV/atom)",
    )
    status: str = Field(
        description="'lower' (below the reference by more than the tolerance), "
        "'not_lower', 'excluded' or 'failed' (no energy)"
    )
    exclusion_reason: str | None = Field(
        None,
        description="'steric_clash', 'incoherent' (unbound atoms or a "
        "non-percolating bond network), 'energy_drop' (larger than the allowed "
        "maximum, likely decomposition) or 'decomposed' (structure_class, if the "
        "GA excludes decomposed structures)",
    )
    structure_class: str | None = Field(
        None,
        description="Geometry of the relaxed structure against the initial one "
        "(VibroML's classify_structure): 'distortion' (same coordination), "
        "'reconstruction' (other coordination) or 'decomposed' (more bond-graph "
        "fragments, new short molecular bonds, or in slab mode a thickness change "
        "above 2 A); a label unless the GA excludes decomposed structures",
    )
    structure_class_reasons: list[str] | None = Field(
        None, description="Why the structure is classified as decomposed"
    )
    generation: int | None = Field(None, description="GA generation")
    ga_parameters: dict[str, Any] | None = Field(
        None,
        description="GA individual: displacement_scale, mode2_ratio, "
        "cell_transformation, supercell, phase_factor, replaced_mode (the mode "
        "replacing the second mode, or None)",
    )


class SoftModeIteration(BaseModel):
    """One iteration of soft-mode following."""

    iteration: int = Field(description="Iteration number, starting at 1")
    structure: Structure = Field(description="Structure whose phonons were analysed")
    is_dynamically_stable: bool = Field(description="Stability of that structure")
    soft_modes: list[SoftMode] = Field(description="Its soft modes")
    reference_energy_per_atom: float | None = Field(
        None, description="Energy per atom of the relaxed structure (eV/atom)"
    )
    candidates: list[SoftModeCandidate] = Field(
        default_factory=list, description="Displaced and relaxed structures"
    )
    selected_candidate: int | None = Field(
        None, description="Index of the candidate followed in the next iteration"
    )


class SoftModeFollowingDoc(StructureMetadata):
    """Result of soft-mode following with VibroML."""

    structure: Structure | None = Field(
        None, description="Final structure (the last one analysed)"
    )
    initial_structure: Structure | None = Field(None, description="Input structure")
    is_dynamically_stable: bool | None = Field(
        None, description="Stability of the final structure"
    )
    stop_reason: str | None = Field(
        None,
        description="'stable', 'no_lower_energy_distortion', 'no_candidates' or "
        "'max_iterations'",
    )
    energy_change_per_atom: float | None = Field(
        None,
        description="Energy per atom of the final structure relative to the relaxed "
        "input structure (eV/atom), when both are known",
    )
    iterations: list[SoftModeIteration] = Field(
        default_factory=list, description="All iterations"
    )
    final_stability: PhononStabilityDoc | None = Field(
        None, description="Stability analysis of the final structure"
    )


class MDStabilityDoc(StructureMetadata):
    """Stability verdict of an MD run, as VibroML's MD stability analysis."""

    structure: Structure | None = Field(
        None, description="Structure the MD supercell was built from"
    )
    supercell_matrix: list[int] | None = Field(
        None, description="Diagonal of the MD supercell matrix"
    )
    temperature: float | None = Field(None, description="Temperature (K)")
    pressure: float | None = Field(None, description="Pressure (GPa)")
    slab: bool | None = Field(
        None, description="2D slab (no barostat along the third cell vector)"
    )
    production_time: float | None = Field(
        None, description="Length of the production run (ps)"
    )
    verdict: str | None = Field(None, description="'STABLE' or 'UNSTABLE'")
    is_stable: bool | None = Field(None, description="True if the verdict is STABLE")
    confidence: str | None = Field(
        None, description="'HIGH', 'MODERATE' or 'LOW' (from the criteria passed)"
    )
    criteria: dict[str, bool] | None = Field(
        None,
        description="rmsd_stable (mean RMSD from the initial supercell below the "
        "threshold, non-increasing), volume_stable (largest volume fluctuation "
        "below the threshold), rdf_stable (RDF correlation of the averaged "
        "structure with the initial one above the threshold), symmetry_stable "
        "(averaged structure keeps the initial space group at some tolerance)",
    )
    reasoning: list[str] | None = Field(None, description="One line per criterion")
    thresholds: dict[str, float] | None = Field(
        None, description="rmsd (A), volume (%) and rdf thresholds"
    )
    rmsd_mean: float | None = Field(None, description="Mean RMSD (A)")
    rmsd_std: float | None = Field(None, description="Standard deviation of the RMSD")
    rmsd_trend: float | None = Field(
        None, description="Slope of the RMSD over the second half (A per frame)"
    )
    volume_max_change: float | None = Field(
        None,
        description="Largest volume fluctuation from the average of the first "
        "500 fs of production (%)",
    )
    volume_mean_change: float | None = Field(
        None, description="Mean volume fluctuation (%)"
    )
    rdf_correlation: float | None = Field(
        None, description="RDF correlation of the averaged and initial structures"
    )
    initial_space_group: str | None = Field(
        None, description="Space group of the initial structure (tolerance 0.01 A)"
    )
    symmetry_sweep: list[dict[str, Any]] | None = Field(
        None,
        description="Space group of the averaged structure at each tolerance "
        "(tolerance, symbol, number, match)",
    )
    energy_mean: float | None = Field(
        None, description="Mean potential energy per atom of production (eV/atom)"
    )
    energy_std: float | None = Field(
        None, description="Its standard deviation (eV/atom)"
    )
    energy_drift: float | None = Field(
        None, description="Slope of the energy per atom (eV/atom per frame)"
    )
    averaged_structure: Structure | None = Field(
        None, description="Average of the last production frames"
    )
    vibroml_version: str | None = Field(None, description="VibroML version used")
