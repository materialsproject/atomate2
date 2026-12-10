"""Definition of base ABINIT job maker."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple

import jobflow
import numpy as np
from jobflow import Maker, Response, job
from pymatgen.util.due import Doi, due

from atomate2 import SETTINGS
from atomate2.abinit.files import write_abinit_input_set
from atomate2.abinit.run import run_abinit
from atomate2.abinit.schemas.calculation import TaskState
from atomate2.abinit.schemas.outfiles import AbinitStoredFile
from atomate2.abinit.schemas.task import AbinitTaskDoc
from atomate2.abinit.utils.common import UnconvergedError
from atomate2.abinit.utils.history import JobHistory

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from abipy.flowtk.events import AbinitCriticalWarning
    from pymatgen.core.structure import Structure

    from atomate2.abinit.sets.base import AbinitInputGenerator, MergeInputGenerator

logger = logging.getLogger(__name__)

__all__ = [
    "MERGE_DATA_OBJECTS",
    "BaseAbinitMaker",
    "JobSetupVars",
    "MergeMaker",
    "abinit_job",
    "setup_job",
]

HANDLE_UNSUCCESSFUL_OPTIONS = ("error", "stop_flow", "stop_children", "continue")


class JobSetupVars(NamedTuple):
    """
    Configuration variables for setting up an ABINIT job.

    Attributes
    ----------
    start_time : float
        Unix timestamp when the job started.
    history : JobHistory
        Job history tracking restarts and previous runs.
    workdir : str
        Working directory path for the job.
    abipy_manager : None
        Manager for AbiPy operations. Currently disabled.
    wall_time : int or None
        Maximum wall time in seconds, or None if no limit.
    """

    start_time: float
    history: JobHistory
    workdir: str
    abipy_manager: None
    wall_time: int | None


def setup_job(
    structure: Structure | None,
    prev_outputs: str | Path | list[str] | None,
    restart_from: str | Path | list[str] | None,
    history: JobHistory | None,
    wall_time: int | None,
) -> JobSetupVars:
    """
    Set up an ABINIT job with configuration and logging.

    This function initializes the job environment, including creating the
    job history, setting up the working directory, and configuring logging.

    Parameters
    ----------
    structure : Structure or None
        A pymatgen Structure object. At least one of structure, prev_outputs,
        or restart_from must be provided.
    prev_outputs : str or Path or list[str] or None
        Path(s) to previous calculation directories to use as inputs.
    restart_from : str or Path or list[str] or None
        Path(s) to previous calculation directories to restart from. If
        provided and history is not None, a restart will be logged.
    history : JobHistory or None
        Job history object. If None, a new JobHistory is created.
    wall_time : int or None
        Maximum wall time in seconds for the job.

    Returns
    -------
    JobSetupVars
        Configuration variables for the job including start time, history,
        working directory, and wall time.

    Raises
    ------
    RuntimeError
        If none of structure, prev_outputs, or restart_from are provided.
    """
    start_time = time.time()

    if structure is None and prev_outputs is None and restart_from is None:
        raise RuntimeError(
            "At least one of structure, prev_outputs or restart_from should be defined."
        )

    if history is None:
        # First time the job is created
        history = JobHistory()
    elif restart_from is not None:
        # Log restart only for automatic restarts (unconverged jobs),
        # not for manual restarts with different parameters
        history.log_restart()

    workdir = os.getcwd()
    history.log_start(workdir=workdir, start_time=start_time)

    # Configure logging to atomate2_abinit.log for all ABINIT-related loggers
    log_handler = logging.FileHandler("atomate2_abinit.log")
    log_handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
    logging.getLogger("pymatgen.io.abinit").addHandler(log_handler)
    logging.getLogger("abipy").addHandler(log_handler)
    logging.getLogger("atomate2").addHandler(log_handler)

    # AbiPy manager currently disabled (needed for autoparal, not yet supported)
    abipy_manager = None

    return JobSetupVars(
        start_time=start_time,
        history=history,
        workdir=workdir,
        abipy_manager=abipy_manager,
        wall_time=wall_time,
    )


_DATA_OBJECTS = [  # either str (TaskDoc fields) or MSONable class
    AbinitStoredFile,
]


def abinit_job(method: Callable) -> job:
    """
    Decorate the ``make`` method of ABINIT job makers.

    This is a thin wrapper around :obj:`~jobflow.core.job.job` that configures common
    settings for all abinit jobs. For example, it ensures that large data objects
    (band structures, density of states, DDB, etc) are all stored in the
    atomate2 data store. It also configures the output schema to be an Abinit
    :obj:`.TaskDocument`.

    Any makers that return Abinit jobs (not flows) should decorate the ``make`` method
    with @abinit_job. For example:

    .. code-block:: python

        class MyAbinitMaker(BaseAbinitMaker):
            @abinit_job
            def make(structure):
                # code to run abinit job.
                pass

    Parameters
    ----------
    method : callable
        A BaseAbinitMaker.make method. This should not be specified directly and is
        implied by the decorator.

    Returns
    -------
    callable
        A decorated version of the make function that will generate Abinit jobs.
    """
    return job(method, data=_DATA_OBJECTS, output_schema=AbinitTaskDoc)


@due.dcite(Doi("10.1063/5.028827"), description="Most recent Abinit paper")
@dataclass
class BaseAbinitMaker(Maker):
    """
    Base ABINIT job maker.

    This is the base class for all ABINIT job makers. It provides common
    functionality for running ABINIT calculations including input generation,
    execution, output parsing, and automatic restart logic.

    Parameters
    ----------
    input_set_generator : AbinitInputGenerator
        Generator for creating ABINIT input files.
    name : str
        The job name. Default is "base abinit job".
    wall_time : int or None
        Maximum wall time in seconds for the job. If None, no limit is set.
    run_abinit_kwargs : dict
        Additional keyword arguments passed to :obj:`.run_abinit`.
    task_document_kwargs : dict[str, Any]
        Additional keyword arguments passed to :obj:`.TaskDoc.from_directory`.
    handle_unsuccessful : str or None
        What to do when the job is still unconverged after the maximum number
        of restarts (``SETTINGS.ABINIT_MAX_RESTARTS``). One of:

        - ``"error"``: raise an :obj:`.UnconvergedError`, the job is FAILED.
        - ``"stop_flow"``: mark the job as COMPLETED, but stop all
          remaining jobs of the flow.
        - ``"stop_children"``: mark the job as COMPLETED, but stop its
          children only.
        - ``"continue"``: mark the job as COMPLETED and continue with the
          workflow as normal.

        If None (default), the value of ``SETTINGS.ABINIT_HANDLE_UNSUCCESSFUL``
        (default ``"error"``) is used. It is resolved when the job runs, so it
        can be set in the ``atomate2.yaml`` settings file (or the
        ``ATOMATE2_ABINIT_HANDLE_UNSUCCESSFUL`` environment variable) of the
        machine executing the job, or overridden per job on the maker.
    """

    input_set_generator: AbinitInputGenerator
    name: str = "base abinit job"
    wall_time: int | None = None
    run_abinit_kwargs: dict[str, Any] = field(default_factory=dict)
    task_document_kwargs: dict[str, Any] = field(default_factory=dict)
    handle_unsuccessful: (
        Literal["error", "stop_flow", "stop_children", "continue"] | None
    ) = None

    # class variables
    CRITICAL_EVENTS: ClassVar[Sequence[AbinitCriticalWarning]] = ()

    def __post_init__(self) -> None:
        """
        Initialize critical events list and validate handle_unsuccessful.

        This converts the class-level CRITICAL_EVENTS tuple to an instance
        list that can be modified per-instance if needed.

        Raises
        ------
        ValueError
            If handle_unsuccessful is neither None nor one of the allowed options.
        """
        self.critical_events = list(self.CRITICAL_EVENTS)
        if (
            self.handle_unsuccessful is not None
            and self.handle_unsuccessful not in HANDLE_UNSUCCESSFUL_OPTIONS
        ):
            raise ValueError(
                f"Invalid handle_unsuccessful={self.handle_unsuccessful!r}, "
                f"should be None or one of {HANDLE_UNSUCCESSFUL_OPTIONS}."
            )

    @property
    def calc_type(self) -> str:
        """Get the type of calculation for this maker."""
        return self.input_set_generator.calc_type

    @abinit_job
    def make(
        self,
        structure: Structure | None = None,
        prev_outputs: str | Path | list[str] | None = None,
        restart_from: str | Path | list[str] | None = None,
        history: JobHistory | None = None,
    ) -> jobflow.Job:
        """
        Create an ABINIT job.

        Parameters
        ----------
        structure : Structure or None
            A pymatgen Structure object. At least one of structure,
            prev_outputs, or restart_from must be provided.
        prev_outputs : str or Path or list[str] or None
            Path(s) to previous calculation directories. Used to chain
            calculations where outputs from previous jobs are needed as
            inputs (e.g., using a previous DEN file).
        restart_from : str or Path or list[str] or None
            Path(s) to previous calculation directories to restart from.
            Used when continuing an unconverged calculation with the same
            parameters.
        history : JobHistory or None
            A JobHistory object tracking previous runs and restarts.

        Returns
        -------
        Response
            A jobflow Response containing an AbinitTaskDoc and potential
            restart jobs if the calculation did not converge.
        """
        # Setup job and get general job configuration
        config = setup_job(
            structure=structure,
            prev_outputs=prev_outputs,
            restart_from=restart_from,
            history=history,
            wall_time=self.wall_time,
        )

        # Write abinit input set
        write_abinit_input_set(
            structure=structure,
            input_set_generator=self.input_set_generator,
            prev_outputs=prev_outputs,
            restart_from=restart_from,
            directory=config.workdir,
        )

        # Run abinit
        run_abinit(
            wall_time=config.wall_time,
            start_time=config.start_time,
            **self.run_abinit_kwargs,
        )

        # Parse ABINIT outputs. User additional_fields (e.g. tags, possibly set
        # via update_taskdoc_kwargs) are merged with the job history dirs.
        task_document_kwargs = dict(self.task_document_kwargs)
        additional_fields = {
            **(task_document_kwargs.pop("additional_fields", None) or {}),
            "history_dirs": config.history.prev_dirs,
        }
        task_doc = AbinitTaskDoc.from_directory(
            Path.cwd(),
            additional_fields=additional_fields,
            **task_document_kwargs,
        )
        task_doc.task_label = self.name
        if len(task_doc.event_report.filter_types(self.critical_events)) > 0:
            task_doc = task_doc.model_copy(update={"state": TaskState.UNCONVERGED})
            task_doc.calcs_reversed[-1] = task_doc.calcs_reversed[-1].model_copy(
                update={"has_abinit_completed": TaskState.UNCONVERGED}
            )

        return self.get_response(
            task_document=task_doc,
            history=config.history,
            max_restarts=SETTINGS.ABINIT_MAX_RESTARTS,
            prev_outputs=prev_outputs,
        )

    def get_response(
        self,
        task_document: AbinitTaskDoc,
        history: JobHistory,
        max_restarts: int = 5,
        prev_outputs: str | tuple | list | Path | None = None,
    ) -> Response:
        """
        Generate a response with restart logic for unconverged calculations.

        This method examines the task document state and determines whether
        to return the result as-is, create a restart job, or stop the workflow
        if maximum restarts are exceeded.

        Parameters
        ----------
        task_document : AbinitTaskDoc
            The task document from the completed calculation.
        history : JobHistory
            Job history tracking previous runs and restarts.
        max_restarts : int
            Maximum number of restart attempts. Default is 5.
        prev_outputs : str or tuple or list or Path or None
            Path(s) to pass to restart jobs for chaining calculations.

        Returns
        -------
        Response
            A jobflow Response. Contains the task document and either:
            - Nothing else if calculation succeeded
            - A replacement job if restarting
            - If max restarts are exceeded, the behaviour depends on
              ``handle_unsuccessful`` (resolved from
              ``SETTINGS.ABINIT_HANDLE_UNSUCCESSFUL`` if None): an
              UnconvergedError is raised ("error"), or the task document is
              returned with stop_children and stop_jobflow set to True
              ("stop_flow"), only stop_children set to True ("stop_children")
              or neither ("continue").
        """
        if task_document.state == TaskState.SUCCESS:
            return Response(
                output=task_document,
            )

        if history.run_number > max_restarts:
            unconverged_error = UnconvergedError(
                self,
                msg=f"Unconverged after {history.run_number} runs.",
                abinit_input=task_document.input.abinit_input,
                history=history,
            )
            # Max restarts exceeded - action depends on handle_unsuccessful,
            # resolved at runtime so that the settings of the machine running
            # the job are used rather than those at import/submission time.
            handle = self.handle_unsuccessful or SETTINGS.ABINIT_HANDLE_UNSUCCESSFUL
            if handle == "error":
                raise unconverged_error
            if handle == "stop_flow":
                return Response(
                    output=task_document,
                    stop_children=True,
                    stop_jobflow=True,
                    stored_data={"error": unconverged_error},
                )
            if handle == "stop_children":
                return Response(
                    output=task_document,
                    stop_children=True,
                    stop_jobflow=False,
                    stored_data={"error": unconverged_error},
                )
            if handle == "continue":
                return Response(
                    output=task_document,
                    stop_children=False,
                    stop_jobflow=False,
                    stored_data={"error": unconverged_error},
                )
            raise RuntimeError(f"Unknown option for handle_unsuccessful: {handle!r}")

        logger.info("Getting restart job.")

        new_job = self.make(
            structure=task_document.structure,
            restart_from=task_document.dir_name,
            prev_outputs=prev_outputs,
            history=history,
        )

        return Response(
            output=task_document,
            replace=new_job,
        )


# ---------------------------------------------------------------------------
# Merge utilities
# ---------------------------------------------------------------------------
# The merge utilities (mrgddb, mrgdv, ...) only differ by their input set
# generator, runner and task document. MergeMaker implements the common job
# logic, so that adding another utility (e.g. mrggkk or mrgscr, not used in
# atomate2 yet) only requires a small subclass, as done in MrgddbMaker and
# MrgdvMaker.

# Large objects (merged files) stored in the atomate2 data store
MERGE_DATA_OBJECTS = [AbinitStoredFile]


@dataclass
class MergeMaker(Maker):
    """
    Base maker for jobs running an ABINIT merge utility.

    Subclasses must define the dataclass fields ``name`` (the job name) and
    ``input_set_generator`` (a :obj:`.MergeInputGenerator`), and a ``make``
    method, decorated with the job decorator of the utility, that calls
    :meth:`_make` with the utility's input writer, runner and task document
    class. The fields are not declared here to keep the subclasses free to set
    their defaults.
    """

    if TYPE_CHECKING:
        # For type checkers only: defined as dataclass fields by the subclasses
        name: str
        input_set_generator: MergeInputGenerator

    @property
    def calc_type(self) -> str:
        """Get the type of calculation for this maker."""
        return self.input_set_generator.calc_type

    def _make(
        self,
        prev_outputs: list[str] | list[list[str]],
        history: JobHistory | None,
        write_input_set: Callable,
        run: Callable,
        task_doc_cls: type[Any],
    ) -> Response:
        """
        Write the input, run the merge utility and parse its outputs.

        Parameters
        ----------
        prev_outputs : list[str] or list[list[str]]
            Directories of the calculations whose outputs are merged. Can be a
            nested list, which is flattened. Required, and must contain at
            least one directory.
        history : JobHistory or None
            A JobHistory object containing the history of previous jobs.
        write_input_set : Callable
            Function writing the input set (e.g. write_mrgddb_input_set).
        run : Callable
            Function running the utility (e.g. run_mrgddb).
        task_doc_cls : type
            Task document class with a ``from_directory`` method.

        Returns
        -------
        Response
            A jobflow Response with the task document as output.

        Raises
        ------
        ValueError
            If prev_outputs is None or empty.
        """
        if not prev_outputs:
            raise ValueError(
                f"prev_outputs is required: no files to merge for {self.calc_type}."
            )
        # Flatten nested list of previous output directories
        flat_prev_outputs: list[str] = [str(p) for p in np.hstack(prev_outputs)]

        config = setup_job(
            structure=None,
            prev_outputs=flat_prev_outputs,
            restart_from=None,
            history=history,
            wall_time=None,
        )
        write_input_set(
            input_set_generator=self.input_set_generator,
            prev_outputs=flat_prev_outputs,
            directory=config.workdir,
        )
        run(start_time=config.start_time)

        task_doc = task_doc_cls.from_directory(Path.cwd())
        task_doc.task_label = self.name
        return Response(output=task_doc)
