"""VibroML soft-mode following, GA search and MD stability with force fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from atomate2.common.flows.vibroml import (
    BaseGASoftModeMaker,
    BaseMDStabilityMaker,
    BaseSoftModeFollowingMaker,
)
from atomate2.forcefields.flows.phonons import PhononMaker
from atomate2.forcefields.jobs import ForceFieldRelaxMaker
from atomate2.forcefields.md import ForceFieldMDMaker

#: Strain mask (xx, yy, zz, yz, xz, xy) of the cell filter that keeps the vacuum
#: axis of a 2D slab fixed
SLAB_STRAIN_MASK = [1, 1, 0, 0, 0, 1]

if TYPE_CHECKING:
    from typing import Self

    from atomate2.forcefields import MLFF


def _with_slab_mask(relax_kwargs: dict) -> dict:
    """Relaxer keyword arguments with the cell-filter mask of a 2D slab."""
    filter_kwargs = {**relax_kwargs.get("filter_kwargs", {}), "mask": SLAB_STRAIN_MASK}
    return {**relax_kwargs, "filter_kwargs": filter_kwargs}


class _FromForceFieldMixin:
    """Constructor with one force field for phonons and relaxations."""

    if TYPE_CHECKING:
        # the makers using this mixin are dataclasses that accept these fields
        def __init__(self, **kwargs: Any) -> None: ...

    @classmethod
    def from_force_field_name(
        cls,
        force_field_name: str | MLFF | dict,
        calculator_kwargs: dict | None = None,
        relax_kwargs: dict | None = None,
        phonon_kwargs: dict | None = None,
        slab: bool = False,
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
            (passed to the ASE relaxer, e.g. ``fmax``; default ``{"fmax": 1e-3}``).
            These relaxations use BFGS with up to 2000 steps.
        phonon_kwargs : dict | None
            Additional keyword arguments of the force-field phonon maker,
            :obj:`~atomate2.forcefields.flows.phonons.PhononMaker`.
        slab : bool
            2D slab with vacuum along the third cell vector, which must be
            perpendicular to the first two. The maker analyses the phonons on a
            2D q-mesh and band path and builds no supercells along the vacuum
            axis, and all cell relaxations (of the initial structure by the
            phonon maker and of the distorted structures) keep the vacuum axis
            fixed (strain mask ``[1, 1, 0, 0, 0, 1]`` of the cell filter).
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
        if slab and phonon_maker.bulk_relax_maker is not None:
            phonon_maker.bulk_relax_maker.relax_kwargs = _with_slab_mask(
                phonon_maker.bulk_relax_maker.relax_kwargs
            )
        # BFGS: along soft modes the energy surface is very flat, and FIRE often
        # stops at its step limit before reaching the distorted minimum
        relax_maker = ForceFieldRelaxMaker(
            force_field_name=force_field_name,
            calculator_kwargs=calculator_kwargs or {},
            relax_kwargs=(_with_slab_mask if slab else dict)(
                relax_kwargs or {"fmax": 1e-3}
            ),
            optimizer_kwargs={"optimizer": "BFGS"},
            steps=2000,
        )
        return cls(
            phonon_maker=phonon_maker, relax_maker=relax_maker, slab=slab, **kwargs
        )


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
    phonon_maker: .PhononMaker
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
    phonon_maker: .PhononMaker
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
