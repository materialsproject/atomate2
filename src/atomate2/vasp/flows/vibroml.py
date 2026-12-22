"""VibroML soft-mode following and GA search with VASP."""

from __future__ import annotations

from dataclasses import dataclass, field

from atomate2.common.flows.vibroml import (
    BaseGASoftModeMaker,
    BaseSoftModeFollowingMaker,
)
from atomate2.vasp.flows.phonons import PhononMaker
from atomate2.vasp.jobs.core import TightRelaxMaker


@dataclass
class SoftModeFollowingMaker(BaseSoftModeFollowingMaker):
    """
    Soft-mode following with VASP.

    See :obj:`.BaseSoftModeFollowingMaker` for the procedure and parameters. The
    default phonon maker relaxes each structure before its phonons (the default
    ``bulk_relax_maker`` of
    :obj:`~atomate2.vasp.flows.phonons.PhononMaker`) and stores the force
    constants.

    The MD stability workflow of VibroML is available only with force fields,
    because it uses the ASE MD protocol. For 2D slabs, VASP cannot keep the vacuum
    axis fixed during relaxation through a mask as the force-field relaxer does;
    an appropriate ISIF or constraint setup must be provided in ``relax_maker``.

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: .PhononMaker
        VASP phonon maker of each structure. It must store the force constants;
        the default is a :obj:`~atomate2.vasp.flows.phonons.PhononMaker` with
        ``store_force_constants=True``.
    relax_maker: TightRelaxMaker
        VASP relaxation of the distorted structures and the reference. The tight
        relaxation converges the flat energy surface along soft modes.
    """

    name: str = "VASP soft mode following"
    phonon_maker: PhononMaker = field(
        default_factory=lambda: PhononMaker(store_force_constants=True)
    )
    relax_maker: TightRelaxMaker = field(default_factory=TightRelaxMaker)


@dataclass
class GASoftModeMaker(BaseGASoftModeMaker):
    """
    Genetic-algorithm search along soft modes with VASP.

    See :obj:`.BaseGASoftModeMaker` for the procedure and parameters. The MD
    stability workflow and the 2D-slab relaxation mask are not available with VASP
    (see :obj:`.SoftModeFollowingMaker`).

    Parameters
    ----------
    name: str
        Name of the flows produced by this maker.
    phonon_maker: .PhononMaker
        VASP phonon maker of each structure. It must store the force constants;
        the default is a :obj:`~atomate2.vasp.flows.phonons.PhononMaker` with
        ``store_force_constants=True``.
    relax_maker: TightRelaxMaker
        VASP relaxation of the GA individuals and the reference. The tight
        relaxation converges the flat energy surface along soft modes.
    """

    name: str = "VASP GA soft mode search"
    phonon_maker: PhononMaker = field(
        default_factory=lambda: PhononMaker(store_force_constants=True)
    )
    relax_maker: TightRelaxMaker = field(default_factory=TightRelaxMaker)
