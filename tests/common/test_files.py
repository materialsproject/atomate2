import io
import subprocess
from pathlib import Path

from atomate2.common.files import (
    copy_files,
    find_and_filter_files,
    gunzip_files,
    gzip_files,
    gzip_output_folder,
)
from atomate2.utils.file_client import FileClient


class _LocalShellSSH:
    """Stand-in for an SSH client that runs commands in a local shell."""

    def exec_command(self, command):
        result = subprocess.run(
            ["/bin/sh", "-c", command], capture_output=True, text=True, check=False
        )
        return None, io.StringIO(result.stdout), io.StringIO(result.stderr)


def test_gunzip_force_overwrites(tmp_path):
    files = ["file1", "file2", "file3"]
    for fname in files:
        f = tmp_path / fname
        f.write_text(fname)
    gzip_files(tmp_path)

    for fname in files:
        f = tmp_path / fname
        f.write_text(f"{fname} overwritten")
    # "file1" in the zipped files and "file1 overwritten" in the unzipped files
    gunzip_files(tmp_path, force=True)

    for fname in files:
        f = tmp_path / fname
        assert f.read_text() == fname

    gzip_files(tmp_path)

    for fname in files:
        f = tmp_path / fname
        f.write_text(f"{fname} overwritten")

    # "file1" in the zipped files and "file1 overwritten" in the unzipped files
    gunzip_files(tmp_path, force="skip")
    for fname in files:
        f = tmp_path / fname
        assert f.read_text() == f"{fname} overwritten"


def test_gunzip_missing_file_keeps_existing(tmp_path):
    existing = tmp_path / "file1"
    existing.write_text("file1")

    gunzip_files(
        tmp_path, include_files=["file1.gz", "file2.gz"], allow_missing=True, force=True
    )

    assert existing.read_text() == "file1"
    assert not (tmp_path / "file2").exists()


def test_copy_files_glob_patterns(tmp_path, monkeypatch):
    src_dir = tmp_path / "prev"
    src_dir.mkdir()
    for name in ("a.dat", "b.dat", "c.txt"):
        (src_dir / name).write_text(name)
    dst_dir = tmp_path / "dst"
    dst_dir.mkdir()
    monkeypatch.chdir(dst_dir)

    copy_files(src_dir, include_files=["*.dat"])

    assert sorted(f.name for f in dst_dir.iterdir()) == ["a.dat", "b.dat"]


def test_zip_outputs(tmp_dir):
    for file_name in ("a", "b"):
        (Path.cwd() / file_name).touch()

    gzip_output_folder(directory=Path.cwd(), setting=False, files_list=["a"])

    assert (Path.cwd() / "a").exists()
    assert not (Path.cwd() / "a.gz").exists()
    assert (Path.cwd() / "b").exists()
    assert not (Path.cwd() / "b.gz").exists()

    gzip_output_folder(directory=Path.cwd(), setting="atomate", files_list=["a"])

    assert not (Path.cwd() / "a").exists()
    assert (Path.cwd() / "a.gz").exists()
    assert (Path.cwd() / "b").exists()
    assert not (Path.cwd() / "b.gz").exists()

    gzip_output_folder(directory=Path.cwd(), setting=True, files_list=["a"])

    assert not (Path.cwd() / "a").exists()
    assert (Path.cwd() / "a.gz").exists()
    assert not (Path.cwd() / "b").exists()
    assert (Path.cwd() / "b.gz").exists()


def test_remote_glob_matches_local(tmp_path):
    for name in ("a.dat", "b.dat"):
        (tmp_path / name).write_text(name)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target").write_text("target")
    (tmp_path / "link.dat").symlink_to(outside / "target")

    client = FileClient()
    client.connections["host"] = {"ssh": _LocalShellSSH(), "sftp": None}

    for pattern in ("*.dat", "link.dat", "*.missing"):
        local = client.glob(tmp_path / pattern)
        remote = client.glob(tmp_path / pattern, host="host")
        assert sorted(remote) == sorted(local), pattern

    files = find_and_filter_files(client, tmp_path, ["*.dat"], None, host="host")
    assert sorted(files) == [Path("a.dat"), Path("b.dat"), Path("link.dat")]
