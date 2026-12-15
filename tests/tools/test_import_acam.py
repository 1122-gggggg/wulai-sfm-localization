"""Offline interface tests. No model, hardware, or operator UI required."""

import hashlib
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import import_acam as tool


def package(path, *, extra=None, corrupt=False):
    files = {f"area_01/model/{name}": b"model" for name in tool.release.MODEL_BINS}
    files["area_01/map.ply"] = b"ply"
    files["area_01/images/v001/00000123.jpg"] = b"image"
    if extra:
        files[extra] = b"rejected"
    manifest = dict(
        schema="acam-portable/v1",
        report=dict(areas=[dict(id="area_01", sources=["v001"])], videos=["道路.mp4"]),
        files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    with ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for k, v in files.items():
            z.writestr(k, v if not corrupt else b"changed")


def test_unpack_offline(tmp_path):
    package(tmp_path / "input.zip")
    work = tmp_path / "定位電腦"
    work.mkdir()
    assert tool.unpack(tmp_path / "input.zip", work) == [work / "area_01"]
    assert (work / "area_01/images/v001/00000123.jpg").read_bytes() == b"image"


@pytest.mark.parametrize(
    "extra", ["../other", "area_01/images/../../../other", "C:/outside", "area_01/execute.py"]
)
def test_reject_arbitrary_members(tmp_path, extra):
    package(tmp_path / "input.zip", extra=extra)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError, match="檔名"):
        tool.unpack(tmp_path / "input.zip", work)
    assert not (tmp_path / "other").exists()


def test_mismatched_digest(tmp_path):
    package(tmp_path / "input.zip", corrupt=True)
    with pytest.raises(ValueError, match="校驗"):
        tool.unpack(tmp_path / "input.zip", tmp_path)


def test_camera_scaling_and_override(tmp_path):
    cam = SimpleNamespace(
        width=640,
        height=360,
        calibration_matrix=lambda: np.array([[430, 0, 318], [0, 431, 182], [0, 0, 1]]),
    )
    assert tool.camera_for_stream(cam)["params"] == [860, 862, 636, 364]
    data = {
        "image_width": 1920,
        "image_height": 1080,
        "images_are_undistorted": True,
        "K": [[1200, 0, 960], [0, 1197, 540], [0, 0, 1]],
    }
    path = tmp_path / "相機.json"
    path.write_text(json.dumps(data))
    assert tool.camera_for_stream(cam, path)["params"] == [800, 798, 640, 360]
    data["images_are_undistorted"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="去畸變"):
        tool.camera_for_stream(cam, path)
