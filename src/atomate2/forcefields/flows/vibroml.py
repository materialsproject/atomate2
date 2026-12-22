"""VibroML soft-mode following, GA search and MD stability with force fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from atomate2.common.flows.vibroml import (
    BaseGASoftModeMaker,
    BaseMDStabilityMaker,
    BaseSoftModeFollowingMaker,
)
from atomate2.forcefields.flows.phonons import PhononMaker
from atomate2.forcefields.jobs import ForceFieldRelaxMaker
from atomate2.forcefields.md import ForceFieldMDMaker

if TYPE_CHECKING:
    from typing import Self

    from atomate2.forcefields import MLFF


class _FromForceFieldMixin:
    """Constructor with one force field for phonons and relaxations."""

    @classmethod
    def from_force_field_name(
        cls,
        force_field_name: str | MLFF | dict,
        calculator_kwargs: dict | None = None,
        relax_kwargs: dict | None = None,
        phonon_kwargs: dict | None = None,
        **kwargs,
    ) -> Self:
        """
        Create the maker with the same force field for phonons and relaxations.

        Parameters
        ----------
        force_field_name : str or .MLFF or dict
            The name of the force field.
        calculator_kwargs : dict | None
            Keyword arguments of the calculator.
        relax_kwargs : dict | None
            Keyword arguments of the relaxations of the distorted structures
            (passed to the ASE relaxer, e.g. ``fmax``; for a 2D slab,
            ``{"filter_kwargs": {"mask": [1, 1, 0, 0, 0, 1]}}`` keeps the vacuum
            axis fixed). These relaxations use BFGS with up to 2000 steps.
        phonon_kwargs : dict | None
            Additional keyword arguments of :obj:`.PhononMaker`.
        **kwargs
            Additional keyword arguments of this maker.

        Returns
        -------
        The maker.
        """
        phonon_maker = PhononMaker.from_force_field_name(
            force_field_name,
            calculator_kwargs=calculator_kwargs,
            **(phonon_kwargs or {}),
        )
        # BFGS: along soft modes the energy surface is very flat, and FIRE often
        # stops at its step limit before reaching the distorted minimum
        relax_maker = ForceFieldRelaxMaker(
            force_field_name=force_field_name,
            calculator_kwargs=calculator_kwargs or {},
            relax_kwargs=relax_kwargs or {"fmax": 1e-3},
            optimizer_kwargs={"optimizer": "BFGS"},
            steps=2000,
        )
        return cls(phonon_maker=phonon_maker, relax_maker=relax_maker, **kwargs)


@dataclass
class SoftModeFollowingMaker(_FromForceFieldMixin, BaseSoftModeFollowingMaker):
    """
    Soft-mode following with a machine-learned force field.

    See :obj:`.BaseSoftModeFollowingMaker` for the procedure and parameters. The
    phonon maker relaxes each structure (``relax_initial_structure=True``) before
    its phonons, so the input structure need not be relaxed.

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: PhononMaker
        Force-field phonon maker of each structure.
    relax_maker: ForceFieldRelaxMaker
        Force-field relaxation of the distorted structures and the reference.
    """

    name: str = "force field soft mode following"
    phonon_maker: PhononMaker = field(default_factory=PhononMaker)
    relax_maker: ForceFieldRelaxMaker = field(
        default_factory=lambda: ForceFieldRelaxMaker(force_field_name="CHGNet")
    )


@dataclass
class GASoftModeMaker(_FromForceFieldMixin, BaseGASoftModeMaker):
    """
    Genetic-algorithm search along soft modes with a machine-learned force field.

    See :obj:`.BaseGASoftModeMaker` for the procedure and parameters.

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: PhononMaker
        Force-field phonon maker of each structure.
    relax_maker: ForceFieldRelaxMaker
        Force-field relaxation of the GA individuals and the reference.
    """

    name: str = "force field GA soft mode search"
    phonon_maker: PhononMaker = field(default_factory=PhononMaker)
    relax_maker: ForceFieldRelaxMaker = field(
        default_factory=lambda: ForceFieldRelaxMaker(force_field_name="CHGNet")
    )


@dataclass
class MDStabilityMaker(BaseMDStabilityMaker):
    """
    VibroML's MD stability analysis with a machine-learned force field.

    See :obj:`.BaseMDStabilityMaker` for the protocol and parameters.

    Parameters
    ----------
    force_field_name: str or .MLFF or dict
        The force field.
    calculator_kwargs: dict
        Keyword arguments of the calculator.
    """

    name: str = "force field MD stability"
    force_field_name: str | MLFF | dict = "CHGNet"
    calculator_kwargs: dict = field(default_factory=dict)

    def md_maker(self, **kwargs) -> ForceFieldMDMaker:
        """Return the force-field MD maker of one stage."""
        return ForceFieldMDMaker(
            force_field_name=self.force_field_name,
            calculator_kwargs=self.calculator_kwargs,
            **kwargs,
        )
