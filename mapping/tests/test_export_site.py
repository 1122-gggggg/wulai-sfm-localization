"""Site export for the localization machine (needs the engine env: pycolmap, numpy)."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pycolmap = pytest.importorskip("pycolmap")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acam import export_site as export  # noqa: E402  (repo root may not be on sys.path)


def _mat_to_quat(matrix) -> list:
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w, x, y, z = (0.25 / s, (matrix[2, 1] - matrix[1, 2]) * s,
                      (matrix[0, 2] - matrix[2, 0]) * s, (matrix[1, 0] - matrix[0, 1]) * s)
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = 2.0 * math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        w, x, y, z = ((matrix[2, 1] - matrix[1, 2]) / s, 0.25 * s,
                      (matrix[0, 1] + matrix[1, 0]) / s, (matrix[0, 2] + matrix[2, 0]) / s)
    elif matrix[1, 1] > matrix[2, 2]:
        s = 2.0 * math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        w, x, y, z = ((matrix[0, 2] - matrix[2, 0]) / s, (matrix[0, 1] + matrix[1, 0]) / s,
                      0.25 * s, (matrix[1, 2] + matrix[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        w, x, y, z = ((matrix[1, 0] - matrix[0, 1]) / s, (matrix[0, 2] + matrix[2, 0]) / s,
                      (matrix[1, 2] + matrix[2, 1]) / s, 0.25 * s)
    return [w, x, y, z]


def _synthetic_run(root: Path, n_images: int = 150, n_points: int = 400) -> Path:
    """A gimbal-like synthetic mapping run: cameras ring the scene, roll ~ 0.

    Writes COLMAP binaries directly (stable format, no pycolmap write API).
    """
    import numpy as np

    run = root / "run"
    model_dir = run / "artifacts/mapping/edm/model"
    model_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    names = [f"vid_a/frame_{i:08d}.jpg" for i in range(n_images)]
    poses = []
    for i in range(n_images):
        yaw = 2 * math.pi * i / n_images
        t = np.array([20.0 * math.cos(yaw), 8.0, 20.0 * math.sin(yaw)])
        z = -t / np.linalg.norm(t)
        x = np.cross(z, [0.0, -1.0, 0.0])
        x = x / np.linalg.norm(x)
        rotation = np.stack([x, np.cross(z, x), z])
        poses.append((i + 1, _mat_to_quat(rotation), (-rotation @ t).tolist()))
    with (model_dir / "cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", 1) + struct.pack("<iiQQ", 1, 1, 1920, 1080))
        stream.write(struct.pack("<4d", 1500.0, 1500.0, 960.0, 540.0))
    with (model_dir / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", n_images))
        for image_id, quat, tvec in poses:
            stream.write(struct.pack("<i4d3di", image_id, *quat, *tvec, 1))
            stream.write(names[image_id - 1].encode() + b"\x00")
            stream.write(struct.pack("<Q", 0))
    points_xyz = rng.uniform(-5, 5, (n_points, 3))
    points_rgb = rng.integers(0, 255, (n_points, 3))
    with (model_dir / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", n_points))
        for i in range(n_points):
            stream.write(struct.pack("<q3d3BdQ", i + 1, *points_xyz[i],
                                    *[int(v) for v in points_rgb[i]], 1.0, 0))
    images = run / "artifacts/keyframes/images/vid_a"
    images.mkdir(parents=True)
    with (run / "artifacts/keyframes/keyframes.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(n_images):
            name = f"frame_{i:08d}.jpg"
            jpeg = b"\xff\xd8" + bytes(64) + b"\xff\xd9"
            (images / name).write_bytes(jpeg)
            stream.write(json.dumps({"video_id": "vid_a", "source_uri": f"vid_a/{name}", "output_name": f"vid_a/{name}",
                                     "image_sha256": hashlib.sha256(jpeg).hexdigest()}) + "\n")
    bank = run / "products/localization"
    bank.mkdir(parents=True)
    (bank / "megaloc_references.names.json").write_text(json.dumps(names))
    np.save(bank / "megaloc_references.npy",
            rng.standard_normal((n_images, 8448)).astype("float32"))
    with (bank / "reference_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for name in names:
            stream.write(json.dumps({"image_name": name, "observations": 10}) + "\n")
    return run


def test_frame_digest_streams_in_order(tmp_path: Path) -> None:
    import hashlib
    d = tmp_path
    (d / "cameras.bin").write_bytes(b"c")
    (d / "images.bin").write_bytes(b"i")
    (d / "points3D.bin").write_bytes(b"p")
    want = hashlib.sha256(b"c" + b"i" + b"p").hexdigest()
    assert export.frame_digest(d) == want


def test_query_camera_rescales_to_stream() -> None:
    import numpy as np
    K = np.array([[1500.0, 0.0, 960.0], [0.0, 1500.0, 540.0], [0.0, 0.0, 1.0]])
    cam = export.query_camera_from_model_K(K, 1920, 1080)
    assert cam == {"model": "PINHOLE", "width": 1280, "height": 720,
                   "params": [1000.0, 1000.0, 640.0, 360.0]}
    with pytest.raises(ValueError, match="aspect"):
        export.query_camera_from_model_K(K, 1920, 1000)


def test_gravity_recovers_down() -> None:
    import numpy as np
    rotations = []
    for i in range(120):
        yaw = 2 * np.pi * i / 120
        z = -np.array([np.cos(yaw), 0.4, np.sin(yaw)])
        z = z / np.linalg.norm(z)
        x = np.cross(z, [0.0, -1.0, 0.0])
        x = x / np.linalg.norm(x)
        rotations.append(np.stack([x, np.cross(z, x), z]))
    rotation, evidence = export.derive_gravity_alignment(np.asarray(rotations))
    assert evidence["n_poses"] == 120 and evidence["residual_deg"] < 5.0
    assert -rotation[2][1] > 0.99  # anti-gravity points -Y in this synthetic world


def test_footage_flown_one_way_does_not_determine_up() -> None:
    rng = np.random.default_rng(3)
    rotations = []
    for yaw, roll in zip(np.radians(rng.normal(0, 1.5, 200)), np.radians(rng.normal(0, 0.5, 200))):
        z = np.array([math.sin(yaw), 0.3, math.cos(yaw)])
        z /= np.linalg.norm(z)
        x = np.cross([math.sin(roll), 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        rotations.append(np.stack([x, np.cross(z, x), z]))
    with pytest.raises(ValueError, match="gravity axis"):
        export.derive_gravity_alignment(np.asarray(rotations))


def test_exporting_again_later_gives_the_same_map(tmp_path: Path) -> None:
    from acam import cli

    run = _synthetic_run(tmp_path)
    frames = []
    for turn in "ab":
        assert cli.main(["export-site", str(run), "--out", str(tmp_path / turn), "--display-name", "River"]) == 0
        site, = (tmp_path / turn).iterdir()
        frames.append(json.loads((site / "localization/direct_bundle.json").read_text())["coordinate_frame_id"])
    assert frames[0] == frames[1] == f"{site.name}_{export.frame_digest(site / 'model')[:12]}"


def test_export_site_validates_against_localization_repo(tmp_path: Path) -> None:
    wulai = Path(__file__).resolve().parents[2]  # 定位端就是同一個 repo 的根目錄
    if not (wulai / "定位演算法/deploy_code/sfm_direct_deploy/direct_map.py").exists():
        pytest.skip("localization repo not checked out")
    run = _synthetic_run(tmp_path)
    site = export.export_site(run, tmp_path / "sites", site_id="unittest01",
                              display_name="Unit Test", release_id="unittest01_20261118")
    assert (site / "site_profile.json").is_file()
    sys.path.insert(0, str(wulai / "定位演算法/deploy_code/sfm_direct_deploy"))
    import direct_map
    assets = direct_map.DirectMapAssets.load(site / "localization/direct_bundle.json")
    assert assets.map_revision_id == "unittest01_20261118"
    assert assets.coordinate_frame_id == f"unittest01_20261118_{export.frame_digest(site / 'model')[:12]}"
    assert assets.bank_name == "sideview"
    assert len(assets.ref_names) == 150
    assert assets.reference_depth_dir is None and assets.intersection_cells is None
    assert assets.ref_centers is not None and assets.ref_yaws is not None


def test_map_filmed_by_another_camera_is_exported_for_the_localizing_camera(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)  # filmed at 1920x1080, f=1500
    anafi = json.loads((Path(export.__file__).resolve().parents[1]
                        / "configs/river_intrinsics_undistorted.json").read_text(encoding="utf-8"))
    site = export.export_site(run, tmp_path / "sites", site_id="other", display_name="Other", release_id="other_1",
                              query_calibration=anafi)
    K = anafi["K"]
    expected = [K[0][0], K[1][1], K[0][2], K[1][2]]
    profile = json.loads((site / "site_profile.json").read_text(encoding="utf-8"))
    localizer = json.loads((site / "localization/direct_localizer_profile.json").read_text(encoding="utf-8"))
    assert profile["query_camera"]["params"] == expected
    assert localizer["intrinsics"]["K"] == K
    # The references keep the camera that filmed them.
    assert list(pycolmap.Reconstruction(str(site / "model")).cameras.values())[0].params.tolist() == [1500, 1500, 960, 540]


def _write_cameras(run: Path, cameras: list) -> None:
    with (run / "artifacts/mapping/edm/model/cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(cameras)))
        for camera_id, (width, height, *params) in enumerate(cameras, 1):
            stream.write(struct.pack("<iiQQ4d", camera_id, 1, width, height, *params))


def test_one_camera_filming_4k_and_1080p_exports_as_one_query_camera(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    _write_cameras(run, [(1920, 1080, 1500.0, 1500.0, 960.0, 540.0), (3840, 2160, 3000.0, 3000.0, 1920.0, 1080.0)])
    site = export.export_site(run, tmp_path / "sites", site_id="both", display_name="Both", release_id="both_1")
    profile = json.loads((site / "site_profile.json").read_text(encoding="utf-8"))
    assert profile["query_camera"]["params"] == [1000.0, 1000.0, 640.0, 360.0]

    _write_cameras(run, [(1920, 1080, 1500.0, 1500.0, 960.0, 540.0), (3840, 2160, 2000.0, 2000.0, 1920.0, 1080.0)])
    with pytest.raises(ValueError, match="different cameras"):
        export.export_site(run, tmp_path / "sites", site_id="two", display_name="Two", release_id="two_1")


def test_the_exported_zip_is_what_the_localization_side_imports(tmp_path: Path) -> None:
    """The handover between the two computers: one ZIP out, the same ZIP in, Chinese map names included."""
    repo = Path(__file__).resolve().parents[2]
    interface = repo / "控制介面程式/operator_interface"
    if not interface.is_dir():
        pytest.skip("localization repo not checked out")
    sys.path[:0] = [str(repo / "控制介面程式"), str(interface)]
    from local_site_assets import LocalSitePackageProvider, extract_site_zip
    from site_profile import load_site_profile

    from acam import cli

    for name in ("控制介面程式", "地圖檔", "定位演算法/deploy_code/sfm_direct_deploy"):
        (tmp_path / "workspace" / name).mkdir(parents=True)

    def boq_bank(images: list[Path], output: Path) -> int:  # the real one needs the BoQ weights and a GPU
        np.save(output, np.zeros((len(images), 16384), dtype=np.float32))
        return len(images)

    provider = LocalSitePackageProvider(tmp_path / "workspace/地圖檔/場域", bank_extractor=boq_bank)
    anafi = Path(export.__file__).resolve().parents[1] / "configs/river_intrinsics_undistorted.json"
    imported = {}
    for name, n_points in (("河濱", 100), ("福和橋", 120)):
        run = _synthetic_run(tmp_path / name, n_images=120, n_points=n_points)
        zip_name = f"定位地圖_{name}.zip"
        assert cli.main(["export-site", str(run), "--out", str(tmp_path / "usb"), "--display-name", name, "--zip",
                         "--zip-name", zip_name, "--replace", "--query-intrinsics", str(anafi)]) == 0
        site = provider.import_folder(extract_site_zip(tmp_path / "usb" / zip_name))
        profile = load_site_profile(site.profile_path)
        imported[profile.site_id] = profile.display_name
        assert list(profile.query_camera.params)[0] == json.loads(anafi.read_text(encoding="utf-8"))["K"][0][0]
    assert list(imported.values()) == ["河濱", "福和橋"] and len(imported) == 2


def test_export_matches_delivery_tree_with_optional_dense(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path, n_images=120, n_points=100)
    from acam.cli import main

    out = tmp_path / "s1"
    assert main(["export-site", str(run), "--out", str(out), "--site-id", "treecheck",
                 "--display-name", "Tree", "--release-id", "treecheck_20261118"]) == 0
    site = out / "treecheck"
    import json as _json
    top = {p.name for p in site.iterdir()}
    assert top == {"site_profile.json", "map", "model", "keyframes", "localization"}, top
    assert {p.name for p in (site / "map").iterdir()} == {"map.ply"}
    assert {p.name for p in (site / "model").iterdir()} == {"cameras.bin", "images.bin", "points3D.bin"}
    assert {p.name for p in (site / "keyframes").iterdir()} == {"keyframes.jsonl", "images"}
    loc_names = {p.name for p in (site / "localization").iterdir()}
    assert {"direct_bundle.json", "direct_localizer_profile.json", "reference_poses.json",
            "T_align_gravity.json", "reference_manifest.jsonl",
            "megaloc_references_sideview.npy", "megaloc_references_sideview.names.json"} <= loc_names
    assert "map_dense.ply" not in loc_names and "map_dense.ply" not in {p.name for p in (site / "map").iterdir()}
    # with dense output present, it ships as map/map_dense.ply and is files[]-listed
    dense_src = run / "products/map/dense/dense.ply"
    dense_src.parent.mkdir(parents=True, exist_ok=True)
    dense_src.write_bytes(b"0123456789ABCDEF")
    from zipfile import ZipFile

    zip_out = tmp_path / "s2"
    assert main(["export-site", str(run), "--out", str(zip_out), "--site-id", "treecheck",
                 "--display-name", "Tree", "--release-id", "treecheck_20261118", "--zip"]) == 0
    archive = zip_out / "treecheck.zip"
    assert list(zip_out.iterdir()) == [archive]
    with ZipFile(archive) as package:
        root = "treecheck/"
        assert all(name.startswith(root) for name in package.namelist())
        payload = {name.removeprefix(root) for name in package.namelist()}
        assert payload == {p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()} | {"map/map_dense.ply"}
        assert package.read(root + "map/map_dense.ply") == dense_src.read_bytes()
        bundle = _json.loads(package.read(root + "localization/direct_bundle.json"))
        assert "../map/map_dense.ply" in [e["path"] for e in bundle["files"]]

@pytest.mark.parametrize("zip_output", [False, True])
def test_failed_export_does_not_leave_a_partial_delivery(tmp_path: Path, zip_output: bool) -> None:
    out = tmp_path / "delivery"
    ids = {"site_id": "retry", "display_name": "Retry", "release_id": "retry_v1", "zip_output": zip_output}
    ambiguous = _synthetic_run(tmp_path / "ambiguous", n_images=1, n_points=10)
    with pytest.raises(ValueError, match="do not determine a unique gravity axis"):
        export.export_site(ambiguous, out, **ids)
    assert not list(out.iterdir())

    valid = _synthetic_run(tmp_path / "valid", n_images=20, n_points=20)
    site = export.export_site(valid, out, **ids)
    assert site.is_file() if zip_output else (site / "site_profile.json").is_file()
    with pytest.raises(FileExistsError, match="already exists"):
        export.export_site(valid, out, **ids)


def test_write_map_ply_filters_extreme_outliers(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    inliers = rng.uniform(-5.0, 5.0, (40, 3))
    outlier = np.array([[25000.0, 0.0, 0.0]])
    points_xyz = np.vstack([inliers, outlier])
    points_rgb = np.full((len(points_xyz), 3), 180, dtype=np.uint8)
    centres = rng.uniform(-20.0, 20.0, (20, 3))
    ply_path = tmp_path / "map.ply"

    export.write_map_ply(points_xyz, points_rgb, ply_path, camera_centres=centres)

    header, body = ply_path.read_bytes().split(b"end_header\n", 1)
    assert b"element vertex 40\n" in header
    coords = np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("r", "u1"), ("g", "u1"), ("b", "u1")])
    assert float(np.max(np.abs(coords["x"]))) < 20.0
