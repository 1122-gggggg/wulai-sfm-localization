"""Offline interface tests for GlueMap+EDM site importer."""

from __future__ import annotations

import hashlib
import json
import struct
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import import_acam as tool


def _gluemap_zip(path, *, extra=None, corrupt=False, include_quickmap_manifest=False):
    files = {f"shore/model/{name}": b"model" for name in ("cameras.bin", "images.bin", "points3D.bin")}
    files["shore/map/map.ply"] = b"ply"
    files["shore/keyframes/images/vid_001/frame_00000123.jpg"] = b"image"
    files["shore/keyframes/keyframes.jsonl"] = b'{"video_id": "vid_001"}\n'
    files["shore/site_profile.json"] = b'{"schema_version": 2}'
    if extra:
        files[extra] = b"rejected"
    bundle_files = []
    for k, v in files.items():
        if k.startswith("shore/model/"):
            rel = "../model/" + k.split("/")[-1]
            bundle_files.append(
                {
                    "path": rel,
                    "sha256": hashlib.sha256(b"changed" if corrupt else v).hexdigest(),
                    "size_bytes": len(v),
                }
            )
    files["shore/localization/direct_bundle.json"] = json.dumps(
        {
            "schema": "direct-localization-bundle/v1",
            "model_sha256": {
                k.split("/")[-1]: hashlib.sha256(b"changed" if corrupt else v).hexdigest()
                for k, v in files.items()
                if k.startswith("shore/model/")
            },
            "files": bundle_files,
        }
    ).encode("utf-8")

    with ZipFile(path, "w") as zf:
        if include_quickmap_manifest:
            zf.writestr("manifest.json", json.dumps({"schema": "acam-portable/v1", "files": {}}))
        for k, v in files.items():
            zf.writestr(k, v)


def test_unpack_gluemap_zip_offline(tmp_path) -> None:
    zip_path = tmp_path / "shore.zip"
    _gluemap_zip(zip_path)
    slug, model_dir, keyframes_jsonl, images_root = tool.resolve_gluemap_source(zip_path, tmp_path / "work")

    assert slug == "shore"
    assert (model_dir / "cameras.bin").read_bytes() == b"model"
    assert keyframes_jsonl.is_file()
    assert (images_root / "vid_001/frame_00000123.jpg").read_bytes() == b"image"


def test_rejects_quickmap_archive(tmp_path) -> None:
    zip_path = tmp_path / "quickmap.zip"
    _gluemap_zip(zip_path, include_quickmap_manifest=True)

    with pytest.raises(ValueError, match="QuickMap"):
        tool.unpack_gluemap_zip(zip_path, tmp_path / "work")


@pytest.mark.parametrize(
    "extra", ["../other", "shore/keyframes/images/../../../other", "C:/outside", "shore/execute.py"]
)
def test_reject_arbitrary_members(tmp_path, extra: str) -> None:
    zip_path = tmp_path / "bad.zip"
    _gluemap_zip(zip_path, extra=extra)
    work = tmp_path / "work"
    work.mkdir()

    with pytest.raises(ValueError, match="檔名"):
        tool.unpack_gluemap_zip(zip_path, work)
    assert not (tmp_path / "other").exists()


def test_mismatched_bundle_digest(tmp_path) -> None:
    zip_path = tmp_path / "corrupt.zip"
    _gluemap_zip(zip_path, corrupt=True)
    work = tmp_path / "work"
    work.mkdir()

    with pytest.raises(ValueError, match="校驗"):
        tool.unpack_gluemap_zip(zip_path, work)


def test_video_components_splits_disconnected_videos() -> None:
    videos = ["vid_a", "vid_b", "vid_c"]
    shared = {("vid_a", "vid_b"): 120, ("vid_a", "vid_c"): 12}

    groups = tool.video_components(shared, videos, min_shared=50)
    assert groups == [["vid_a", "vid_b"], ["vid_c"]]


def test_write_clean_map_ply_filters_far_outliers(tmp_path) -> None:
    rng = np.random.default_rng(7)
    inliers = rng.uniform(-6.0, 6.0, (40, 3))
    outlier = np.array([[25000.0, 0.0, 0.0]])
    points_xyz = np.vstack([inliers, outlier])
    points_rgb = np.full((len(points_xyz), 3), 200, dtype=np.uint8)
    centres = rng.uniform(-15.0, 15.0, (20, 3))
    ply_path = tmp_path / "map.ply"

    kept = tool.write_clean_map_ply(points_xyz, points_rgb, ply_path, camera_centres=centres)

    assert kept == 40
    header, body = ply_path.read_bytes().split(b"end_header\n", 1)
    assert b"element vertex 40\n" in header
    record = struct.Struct("<fffBBB")
    max_x = max(abs(record.unpack_from(body, i * record.size)[0]) for i in range(40))
    assert max_x < 15.0


def test_camera_scaling_and_override(tmp_path) -> None:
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


def test_derive_area_gravity_supports_smaller_gluemap_subareas(tmp_path) -> None:
    tool.configure_paths()
    import sys

    sys.path.insert(0, str(tool.ROOT / "定位演算法/validation"))
    poses = {}
    for i in range(30):
        yaw = 2.0 * np.pi * i / 30
        forward = np.array([np.cos(yaw), 0.3, np.sin(yaw)])
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, -1.0, 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rot = np.stack([right, down, forward])
        poses[f"vid/frame_{i:04d}.jpg"] = {"R": rot.tolist(), "t": [float(i), 0.0, 0.0]}
    poses_path = tmp_path / "reference_poses.json"
    poses_path.write_text(json.dumps({"poses": poses}), encoding="utf-8")
    align_path = tmp_path / "T_align_gravity.json"

    tool._derive_area_gravity(poses_path, align_path, "subarea_test", 30)

    doc = json.loads(align_path.read_text(encoding="utf-8"))
    assert doc["schema"] == "sfm-align/v2"
    assert doc["derivation"]["n_poses"] == 30
    assert abs(doc["gravity_glomap"][1] - 1.0) < 1e-6
