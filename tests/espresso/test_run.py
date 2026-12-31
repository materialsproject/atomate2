import shlex
import subprocess

import pytest

from atomate2.espresso.run import run_espresso


def test_run_espresso(tmp_path, monkeypatch):
    # a program in a directory with a space that prints its arguments
    program = tmp_path / "quantum espresso" / "pw.x"
    program.parent.mkdir()
    program.write_text('#!/bin/sh\necho "$@"\n')
    program.chmod(0o755)
    monkeypatch.chdir(tmp_path)

    run_espresso(f"{shlex.quote(str(program))} -nk 2", "pw.in", "pw.out")
    assert (tmp_path / "pw.out").read_text() == "-nk 2 -in pw.in\n"

    program.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(subprocess.CalledProcessError):
        run_espresso(shlex.quote(str(program)), "pw.in", "pw.out")
