"""VibroML soft-mode following with VASP."""

from __future__ import annotations

from dataclasses import dataclass, field

from atomate2.common.flows.vibroml import BaseSoftModeFollowingMaker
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
