"""Jobs for MP absorption calculations."""

from dataclasses import dataclass, field

from pymatgen.io.vasp.sets import MPAbsorptionSet, VaspInputGenerator

from atomate2.vasp.jobs.base import BaseVaspMaker


@dataclass
class IPAMaker(BaseVaspMaker):
    """
    Maker to create VASP independent-particle approximation (IPA) optics jobs.

    Computes the frequency-dependent dielectric function with ``LOPTICS``, starting
    from the WAVECAR and CHGCAR of a previous static calculation. NBANDS is increased
    from the previous run by ``MPAbsorptionSet.nbands_factor``.

    Parameters
    ----------
    name : str
        The job name.
    input_set_generator : .VaspInputGenerator
        A generator used to make the input set.
    write_input_set_kwargs : dict
        Keyword arguments that will get passed to :obj:`.write_vasp_input_set`.
    copy_vasp_kwargs : dict
        Keyword arguments that will get passed to :obj:`.copy_vasp_outputs`.
    run_vasp_kwargs : dict
        Keyword arguments that will get passed to :obj:`.run_vasp`.
    task_document_kwargs : dict
        Keyword arguments that will get passed to :obj:`.TaskDoc.from_directory`.
    stop_children_kwargs : dict
        Keyword arguments that will get passed to :obj:`.should_stop_children`.
    write_additional_data : dict
        Additional data to write to the current directory. Given as a dict of
        {filename: data}. Note that if using FireWorks, dictionary keys cannot contain
        the "." character which is typically used to denote file extensions. To avoid
        this, use the ":" character, which will automatically be converted to ".". E.g.
        ``{"my_file:txt": "contents of the file"}``.
    """

    name: str = "IPA maker"
    input_set_generator: VaspInputGenerator = field(
        default_factory=lambda: MPAbsorptionSet(mode="IPA")
    )
    copy_vasp_kwargs: dict = field(
        default_factory=lambda: {"additional_vasp_files": ("WAVECAR", "CHGCAR")}
    )


@dataclass
class RPAMaker(BaseVaspMaker):
    """
    Maker to create VASP random-phase approximation (RPA) dielectric jobs.

    Computes the dielectric function including local-field effects with
    ``ALGO = Chi``, starting from the WAVECAR and WAVEDER of a previous IPA
    calculation. NKREDX/Y/Z are set from the previous k-point mesh.

    Parameters
    ----------
    name : str
        The job name.
    input_set_generator : .VaspInputGenerator
        A generator used to make the input set.
    write_input_set_kwargs : dict
        Keyword arguments that will get passed to :obj:`.write_vasp_input_set`.
    copy_vasp_kwargs : dict
        Keyword arguments that will get passed to :obj:`.copy_vasp_outputs`.
    run_vasp_kwargs : dict
        Keyword arguments that will get passed to :obj:`.run_vasp`.
    task_document_kwargs : dict
        Keyword arguments that will get passed to :obj:`.TaskDoc.from_directory`.
    stop_children_kwargs : dict
        Keyword arguments that will get passed to :obj:`.should_stop_children`.
    write_additional_data : dict
        Additional data to write to the current directory. Given as a dict of
        {filename: data}. Note that if using FireWorks, dictionary keys cannot contain
        the "." character which is typically used to denote file extensions. To avoid
        this, use the ":" character, which will automatically be converted to ".". E.g.
        ``{"my_file:txt": "contents of the file"}``.
    """

    name: str = "RPA maker"
    input_set_generator: VaspInputGenerator = field(
        default_factory=lambda: MPAbsorptionSet(mode="RPA")
    )
    copy_vasp_kwargs: dict = field(
        default_factory=lambda: {"additional_vasp_files": ("WAVECAR", "WAVEDER")}
    )
