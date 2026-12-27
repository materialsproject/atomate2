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
        "first",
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
