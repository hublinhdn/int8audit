import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prepare_cub200", Path(__file__).resolve().parents[1] / "scripts" / "prepare_cub200.py")
prepare_cub200 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_cub200)


def _fake_cub(tmp_path):
    images = tmp_path / "CUB_200_2011" / "images"
    for name in ["001.Black_footed_Albatross", "100.Brown_Pelican", "101.White_Pelican", "200.Common_Yellowthroat"]:
        (images / name).mkdir(parents=True)
        (images / name / "a.jpg").write_bytes(b"x")
    return tmp_path / "CUB_200_2011"


def test_links_only_the_test_classes(tmp_path):
    out = tmp_path / "cub200_test"
    prepare_cub200.link_test_classes(_fake_cub(tmp_path), out)
    assert sorted(p.name for p in out.iterdir()) == ["101.White_Pelican", "200.Common_Yellowthroat"]
    assert (out / "101.White_Pelican" / "a.jpg").exists()


def test_refuses_a_folder_without_images(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_cub200.link_test_classes(tmp_path, tmp_path / "out")
