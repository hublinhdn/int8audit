import importlib.util
import io
import tarfile
import warnings
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_data", Path(__file__).resolve().parents[1] / "scripts" / "fetch_data.py")
fetch_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_data)


def _archive(tmp_path, name):
    path = tmp_path / "a.tgz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = 2
        tar.addfile(info, io.BytesIO(b"ok"))
    return path


def test_safe_extract_writes_files_without_deprecation_warning(tmp_path):
    archive = _archive(tmp_path, "set/val/x.txt")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fetch_data.safe_extract(archive, tmp_path / "out")
    assert (tmp_path / "out" / "set" / "val" / "x.txt").read_bytes() == b"ok"


def test_safe_extract_refuses_parent_path(tmp_path):
    archive = _archive(tmp_path, "../escape.txt")
    with pytest.raises(ValueError):
        fetch_data.safe_extract(archive, tmp_path / "out")
