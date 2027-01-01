import os
from pathlib import Path

from atomate2.common.files import (
    copy_files,
    delete_files,
    gunzip_files,
    gzip_files,
    gzip_output_folder,
    rename_files,
)
from atomate2.utils.file_client import FileClient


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


class _FakeSSH:
    def __init__(self, home):
        self.home = home

    def exec_command(self, command):
        # only ``readlink -f <path>`` is used; relative paths resolve from home
        path = os.path.join(self.home, command.removeprefix("readlink -f "))
        return None, [os.path.realpath(path) + "\n"], None


class _FakeSFTP:
    listdir = staticmethod(os.listdir)
    lstat = staticmethod(os.lstat)
    unlink = staticmethod(os.unlink)
    rename = staticmethod(os.rename)


def _remote_file_client(host, home):
    file_client = FileClient()
    file_client.connections[host] = {"ssh": _FakeSSH(home), "sftp": _FakeSFTP()}
    return file_client


def test_remote_rename_and_delete_files(tmp_path):
    host = "remote.host"
    file_client = _remote_file_client(host, home=tmp_path)
    for fname in ("file1", "file2", "file4"):
        (tmp_path / fname).write_text(fname)

    rename_files({"file1": "file3"}, tmp_path, host=host, file_client=file_client)
    assert sorted(os.listdir(tmp_path)) == ["file2", "file3", "file4"]

    file_client.remove("file4", host=host)
    assert sorted(os.listdir(tmp_path)) == ["file2", "file3"]

    delete_files(tmp_path, host=host, file_client=file_client)
    assert os.listdir(tmp_path) == []
