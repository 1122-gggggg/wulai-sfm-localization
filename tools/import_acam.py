"""Import a GlueMap+EDM export ZIP or run directory into the local DIRECT site library."""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import queue
import re
import shutil
import stat
import struct
import sys
import threading
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

import build_direct_site_release as release

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / release.DEPLOY_PACKAGE_ORIGINAL
SITES = ROOT / "地圖檔/場域"

_ZIP_MAX_FILES = 10_000
_ZIP_MAX_BYTES = 8 * 1024**3
_MIN_AREA_POSES = 20
_MIN_SHARED_POINTS = 50
_MAP_PLY_TARGET_POINTS = 150_000

_GLUEMAP_ZIP_MEMBER = re.compile(
    r"[A-Za-z0-9._-]+/(?:"
    r"site_profile\.json"
    r"|來源影片\.txt"
    r"|map/[A-Za-z0-9._-]+\.ply"
    r"|model/(?:cameras|images|points3D|rigs|frames)\.bin"
    r"|keyframes/keyframes\.jsonl"
    r"|keyframes/images/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.(?:jpg|jpeg|png)"
    r"|localization/[A-Za-z0-9._-]+"
    r")"
)
_REF_IMAGE_NAME = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.(?:jpg|jpeg|png)")


def configure_paths() -> None:
    """Expose deploy and operator interface modules for CLI and GUI entrypoints."""
    for path in (DEPLOY, ROOT / "控制介面程式", ROOT / "控制介面程式/operator_interface"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return slug or "gluemap_site"


def _copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _validate_zip_member(name: str, external_attr: int) -> None:
    if "\\" in name or name.startswith("/") or ".." in name.split("/"):
        raise ValueError("地圖包內含不允許的檔名。")
    if stat.S_ISLNK(external_attr >> 16):
        raise ValueError("地圖包內含不允許的符號連結。")
    if not _GLUEMAP_ZIP_MEMBER.fullmatch(name):
        raise ValueError("地圖包內含不允許的檔名。")


def _verify_extracted_bundle(site_dir: Path) -> None:
    bundle_path = site_dir / "localization/direct_bundle.json"
    if not bundle_path.is_file():
        return
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    for name, expected in bundle.get("model_sha256", {}).items():
        model_file = site_dir / "model" / name
        if not model_file.is_file() or release.sha256_file(model_file) != expected:
            raise ValueError(f"地圖校驗失敗，請重新複製。檔案 model/{name}")
    for entry in bundle.get("files", []):
        rel = entry.get("path", "")
        expected = entry.get("sha256", "")
        target = (bundle_path.parent / rel).resolve()
        if site_dir.resolve() not in target.parents:
            raise ValueError("地圖包內含不允許的檔名。")
        if not target.is_file() or release.sha256_file(target) != expected:
            raise ValueError(f"地圖校驗失敗，請重新複製。檔案 {rel}")


def unpack_gluemap_zip(archive: Path, staging: Path) -> Path:
    """Safely unpack a GlueMap export-site ZIP and verify bundle digests."""
    with ZipFile(archive) as zf:
        entries = [info for info in zf.infolist() if not info.is_dir()]
        names = [info.filename for info in entries]
        if "manifest.json" in names:
            raw_manifest = json.loads(zf.read("manifest.json"))
            if isinstance(raw_manifest, dict) and raw_manifest.get("schema") == "acam-portable/v1":
                raise ValueError(
                    "不支援 QuickMap 地圖包；請使用 GlueMap 匯出的場域 ZIP 或建圖資料夾。"
                )
        if not entries or len(entries) > _ZIP_MAX_FILES or len(set(names)) != len(entries):
            raise ValueError("地圖包檔案為空、重複或超過數量上限。")
        total_bytes = sum(info.file_size for info in entries)
        if total_bytes > _ZIP_MAX_BYTES:
            raise ValueError("地圖包超過大小上限。")
        staging.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(staging).free < total_bytes + 256 * 1024**2:
            raise OSError("磁碟空間不足，請先清出空間再匯入。")
        for info in entries:
            _validate_zip_member(info.filename, info.external_attr)
        raw_root = staging / "raw"
        raw_root.mkdir(parents=True, exist_ok=True)
        for info in entries:
            target = raw_root / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    top_dirs = [p for p in raw_root.iterdir() if p.is_dir()]
    if len(top_dirs) != 1:
        raise ValueError("找不到單一 GlueMap 場域根目錄。")
    site_dir = top_dirs[0]
    _verify_extracted_bundle(site_dir)
    return site_dir


def resolve_gluemap_source(source: Path, staging: Path) -> tuple[str, Path, Path, Path]:
    """Return (slug, model_dir, keyframes_jsonl, images_root) for ZIP or directory."""
    if source.is_file() and source.suffix.lower() == ".zip":
        root = unpack_gluemap_zip(source, staging)
        slug = _sanitize_slug(source.stem)
        return slug, root / "model", root / "keyframes/keyframes.jsonl", root / "keyframes/images"
    if not source.is_dir():
        raise ValueError(f"找不到 GlueMap 場域 ZIP 或資料夾：{source}")
    candidate = source / "run" if (source / "run/artifacts/mapping/edm/model").is_dir() else source
    if (candidate / "artifacts/mapping/edm/model").is_dir():
        return (
            _sanitize_slug(source.name),
            candidate / "artifacts/mapping/edm/model",
            candidate / "artifacts/keyframes/keyframes.jsonl",
            candidate / "artifacts/keyframes/images",
        )
    if (candidate / "model").is_dir() and (candidate / "keyframes/images").is_dir():
        return (
            _sanitize_slug(source.name),
            candidate / "model",
            candidate / "keyframes/keyframes.jsonl",
            candidate / "keyframes/images",
        )
    raise ValueError("資料夾不是 GlueMap 匯出場域或 run 輸出（缺少 model 與 keyframes）。")


def video_components(
    shared: dict[tuple[str, str], int], videos: list[str], min_shared: int = _MIN_SHARED_POINTS
) -> list[list[str]]:
    """Group videos connected by >= min_shared shared 3D landmarks."""
    parent = {video: video for video in videos}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (left, right), count in shared.items():
        if count >= min_shared:
            parent[find(left)] = find(right)
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for video in videos:
        groups[find(video)].append(video)
    return sorted((sorted(group) for group in groups.values()), key=lambda g: (-len(g), g))


def _load_video_labels(keyframes_jsonl: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not keyframes_jsonl.is_file():
        return labels
    for line in keyframes_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vid = str(row.get("video_id", "")).strip()
        if not vid or vid in labels:
            continue
        source_uri = str(row.get("source_uri") or "").strip()
        session_id = str(row.get("session_id") or "").strip()
        if source_uri:
            labels[vid] = Path(source_uri).name
        elif session_id:
            labels[vid] = session_id
        else:
            labels[vid] = vid
    return labels


def write_clean_map_ply(
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
    path: Path,
    *,
    camera_centres: np.ndarray | None = None,
    target_points: int = _MAP_PLY_TARGET_POINTS,
) -> int:
    """Write an outlier-filtered binary little-endian RGB PLY for display."""
    finite = np.isfinite(points_xyz).all(axis=1)
    xyz = np.asarray(points_xyz[finite], dtype=np.float64)
    rgb = np.asarray(points_rgb[finite], dtype=np.uint8)
    if not len(xyz):
        raise ValueError("點雲不含任何有效 3D 點。")
    if camera_centres is not None and len(camera_centres) >= 2:
        center = np.median(camera_centres, axis=0)
        cam_r95 = float(np.percentile(np.linalg.norm(camera_centres - center, axis=1), 95))
        max_r = max(8.0 * cam_r95, 50.0)
        keep = np.linalg.norm(xyz - center, axis=1) <= max_r
        if int(np.count_nonzero(keep)) > 0:
            xyz, rgb = xyz[keep], rgb[keep]
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    xyz, rgb = xyz[order], rgb[order]
    stride = max(1, int(math.ceil(len(xyz) / max(1, target_points))))
    xyz, rgb = xyz[::stride], rgb[::stride]
    record = struct.Struct("<fffBBB")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(xyz)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n"
            ).encode("ascii")
        )
        chunk = bytearray()
        for (x, y, z), (r, g, b) in zip(xyz.tolist(), rgb.tolist()):
            chunk += record.pack(float(x), float(y), float(z), int(r), int(g), int(b))
            if len(chunk) >= 1 << 20:
                stream.write(chunk)
                chunk = bytearray()
        stream.write(chunk)
    return len(xyz)


def _model_camera_centres(reconstruction) -> np.ndarray:
    centres: list[np.ndarray] = []
    for image in reconstruction.images.values():
        cam_from_world = (
            image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        )
        matrix = np.asarray(cam_from_world.matrix(), dtype=np.float64)
        centres.append(-matrix[:3, :3].T @ matrix[:3, 3])
    return np.asarray(centres, dtype=np.float64)


def _shared_video_counts(reconstruction) -> tuple[list[str], dict[tuple[str, str], int]]:
    video_of = {iid: im.name.split("/")[0] for iid, im in reconstruction.images.items()}
    counts: dict[tuple[str, str], int] = collections.Counter()
    for point in reconstruction.points3D.values():
        vids = sorted({video_of[el.image_id] for el in point.track.elements if el.image_id in video_of})
        for pair in itertools.combinations(vids, 2):
            counts[pair] += 1
    return sorted(set(video_of.values())), counts


def _prune_component_model(model_dir: Path, keep_videos: set[str], out_model: Path) -> object:
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    for image in list(rec.images.values()):
        if image.name.split("/")[0] not in keep_videos:
            rec.deregister_frame(image.frame_id)
    out_model.mkdir(parents=True, exist_ok=True)
    rec.write_binary(str(out_model))
    return pycolmap.Reconstruction(str(out_model))


def prepare_gluemap_areas(
    model_dir: Path,
    keyframes_jsonl: Path,
    images_root: Path,
    work_dir: Path,
) -> list[Path]:
    """Split a GlueMap reconstruction into connected areas when needed."""
    import pycolmap

    for name in release.FRAME_DIGEST_BINS:
        if not (model_dir / name).is_file():
            raise ValueError(f"GlueMap 模型缺少必要檔案：{name}")
    src = pycolmap.Reconstruction(str(model_dir))
    if src.num_reg_images() == 0 or src.num_points3D() == 0:
        raise ValueError("GlueMap 模型沒有已註冊影像或 3D 點雲。")

    videos, shared = _shared_video_counts(src)
    components = video_components(shared, videos, min_shared=_MIN_SHARED_POINTS)
    per_video_imgs = collections.Counter(im.name.split("/")[0] for im in src.images.values())
    components.sort(key=lambda g: (-sum(per_video_imgs[v] for v in g), g))
    labels = _load_video_labels(keyframes_jsonl)

    areas: list[Path] = []
    for index, group in enumerate(components, start=1):
        area_dir = work_dir / f"area_{index:02d}"
        keep = set(group)
        sub = _prune_component_model(model_dir, keep, area_dir / "model")
        if sub.num_reg_images() < _MIN_AREA_POSES:
            raise ValueError(
                f"{area_dir.name} 只有 {sub.num_reg_images()} 張有效畫面，需至少 {_MIN_AREA_POSES} 張。"
            )
        for image in sub.images.values():
            src_img = images_root / image.name
            if not src_img.is_file():
                raise ValueError(f"缺少關鍵影像：{image.name}")
            _copy_or_link(src_img, area_dir / "images" / image.name)
        source_names = sorted({labels.get(v, v) for v in group})
        (area_dir / "來源影片.txt").write_text("、".join(source_names), encoding="utf-8")
        pts_xyz = np.array([pt.xyz for pt in sub.points3D.values()], dtype=np.float64)
        pts_rgb = np.array([pt.color for pt in sub.points3D.values()], dtype=np.uint8)
        write_clean_map_ply(pts_xyz, pts_rgb, area_dir / "map.ply", camera_centres=_model_camera_centres(sub))
        areas.append(area_dir)
    return areas


def camera_for_stream(camera, calibration: Path | None = None) -> dict:
    """Validate and rescale model or supplied PINHOLE camera to 1280x720."""
    if calibration:
        raw = json.loads(Path(calibration).read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or raw.get("images_are_undistorted") is not True
            or raw.get("camera_model", "PINHOLE") != "PINHOLE"
        ):
            raise ValueError("請提供已去畸變的 PINHOLE 相機參數。")
        w, h, k = raw["image_width"], raw["image_height"], np.asarray(raw["K"], dtype=float)
    else:
        w, h, k = camera.width, camera.height, camera.calibration_matrix()
    if (
        not w > 0
        or not h > 0
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not 0 < k[0, 2] < w
        or not 0 < k[1, 2] < h
        or k[0, 1] != 0
        or k[1, 0] != 0
        or list(k[2]) != [0, 0, 1]
    ):
        raise ValueError("相機參數錯誤，請檢查寬高、焦距及光心。")
    width, height = 1280, round(1280 * h / w)
    if height != 720:
        raise ValueError("目前 DIRECT 串流為 16:9。請提供實際定位相機的 16:9 內參。")
    return dict(
        model="PINHOLE",
        width=width,
        height=height,
        params=[
            k[0, 0] * width / w,
            k[1, 1] * height / h,
            k[0, 2] * width / w,
            k[1, 2] * height / h,
        ],
    )


def _derive_area_gravity(poses_path: Path, align_path: Path, frame_name: str, num_poses: int) -> None:
    if num_poses >= 100:
        release.derive_gravity(poses_path, align_path, frame_name)
        return
    import derive_map_gravity as dmg

    rotations = dmg.load_rotations(poses_path)
    if len(rotations) < _MIN_AREA_POSES:
        raise ValueError(f"至少需要 {_MIN_AREA_POSES} 張姿態才能推算重力，實際 {len(rotations)}")
    right, down = rotations[:, 0], rotations[:, 1]
    _, eigenvectors = np.linalg.eigh(np.einsum("ni,nj->ij", right, right))
    gravity = eigenvectors[:, 0] / np.linalg.norm(eigenvectors[:, 0])
    agreement = float(np.mean(down @ gravity))
    if agreement < 0.0:
        gravity, agreement = -gravity, -agreement
    if agreement < dmg.MIN_SIGN_AGREEMENT:
        raise ValueError("無法判斷重力朝向。")
    residual_p95 = float(np.percentile(np.abs(right @ gravity), 95))
    residual_deg = math.degrees(math.asin(min(1.0, residual_p95)))
    if residual_deg > dmg.MAX_RESIDUAL_DEG:
        raise ValueError(f"相機水平滾轉誤差過大（p95={residual_deg:.2f} deg），無法推算重力。")
    rot = dmg.basis_from_gravity(gravity)
    aligned = dmg.camera_centres(poses_path) @ rot.T
    extent = (aligned.max(axis=0) - aligned.min(axis=0)).tolist()
    deviation = math.degrees(
        math.acos(float(np.clip(np.dot(rot[2], np.array([0.0, -1.0, 0.0])), -1.0, 1.0)))
    )
    release.write_json(
        align_path,
        {
            "schema": "sfm-align/v2",
            "frame_from": f"{frame_name}_glomap",
            "frame_to": f"{frame_name}_gravity_aligned_Zup",
            "R": rot.tolist(),
            "t": [0.0, 0.0, 0.0],
            "note": "p_aligned = R @ p_glomap. Z is up (anti-gravity), X keeps the GLOMAP +X azimuth.",
            "gravity_glomap": gravity.tolist(),
            "derivation": {
                "method": "smallest eigenvector of sum(right_i right_i^T) over camera X axes",
                "assumption": "gimbal holds roll ~0, so every camera right axis is horizontal",
                "sign_convention": "gravity points DOWN, resolved against the mean camera down axis (never against a world axis)",
                "n_poses": int(len(rotations)),
                "residual_right_dot_g_p95": residual_p95,
                "residual_deg_p95": residual_deg,
                "sign_agreement": agreement,
                "deviation_from_old_Yup_deg": deviation,
                "source_poses": poses_path.name,
                "tool": "tools/import_acam.py",
            },
            "aligned_extent": {"camera_bbox": extent, "height_range": extent[2]},
        },
    )


def generate_bank(area: Path, model, extractor, loc: Path) -> list[str]:
    """Extract 16384-D BoQ descriptors and write keyframes/reference manifests."""
    images = area / "keyframes/images"
    images.parent.mkdir(parents=True, exist_ok=True)
    (area / "images").rename(images)
    names = sorted(im.name for im in model.images.values())
    found = {p.relative_to(images).as_posix() for p in images.rglob("*") if p.is_file()}
    if not names or any(not _REF_IMAGE_NAME.fullmatch(n) for n in names) or set(names) != found:
        raise ValueError("參考影像與立體模型不一致。")
    with (
        (images.parent / "keyframes.jsonl").open("w", encoding="utf-8") as frames,
        (loc / "reference_manifest.jsonl").open("w", encoding="utf-8") as refs,
    ):
        for name in names:
            kf = dict(output_name=name, video_id=name.split("/")[0], image_sha256=release.sha256_file(images / name))
            rf = dict(image_name=name, observations=model.find_image_with_name(name).num_points3D)
            print(json.dumps(kf), file=frames)
            print(json.dumps(rf), file=refs)
    bank = extractor.extract_bank([images / name for name in names], batch_size=4)
    np.save(loc / "boq_references_sideview.npy", bank, allow_pickle=False)
    release.write_json(loc / "boq_references_sideview.names.json", names)
    return names


def write_bundle(loc: Path, identity: str, frame: str) -> str:
    """Write direct_bundle.json referencing only present COLMAP binaries and BoQ bank."""
    model_dir = loc.parent / "model"
    present_bins = [n for n in release.MODEL_BINS if (model_dir / n).is_file()]
    files = [f"../model/{n}" for n in present_bins] + [
        "../keyframes/keyframes.jsonl",
        "reference_manifest.jsonl",
        "boq_references_sideview.npy",
        "boq_references_sideview.names.json",
    ]
    return release.write_json(
        loc / "direct_bundle.json",
        {
            "schema": "direct-localization-bundle/v1",
            "map_revision_id": identity,
            "coordinate_frame_id": frame,
            "model_dir": "../model",
            "keyframes_manifest": "../keyframes/keyframes.jsonl",
            "keyframes_images_root": "../keyframes/images",
            "reference_manifest": "reference_manifest.jsonl",
            "reference_bank": {
                "name": "sideview-boq",
                "descriptors": "boq_references_sideview.npy",
                "names": "boq_references_sideview.names.json",
            },
            "intersection_cells": None,
            "reference_depth_dir": None,
            "model_sha256": {n: release.sha256_file(model_dir / n) for n in present_bins},
            "files": [
                dict(
                    path=rel,
                    sha256=release.sha256_file(loc / rel),
                    size_bytes=(loc / rel).stat().st_size,
                )
                for rel in files
            ],
        },
    )


def convert(
    area: Path,
    managed: Path,
    extractor,
    calibration: Path | None,
    *,
    site_id: str,
    display_name: str,
) -> str:
    """Convert one GlueMap area into a validated DIRECT site folder."""
    import pycolmap
    from local_site_assets import LocalSitePackageProvider

    model = pycolmap.Reconstruction(area / "model")
    if model.num_reg_images() < _MIN_AREA_POSES:
        raise ValueError(
            f"{area.name} 只有 {model.num_reg_images()} 張有效畫面，需至少 {_MIN_AREA_POSES} 張。"
        )
    digest = release.frame_digest(area / "model")
    camera = camera_for_stream(model.camera(min(model.cameras.keys())), calibration)
    frame = f"{site_id}_{digest[:12]}"
    loc = area / "localization"
    loc.mkdir()
    names = generate_bank(area, model, extractor, loc)
    poses = loc / "reference_poses.json"
    pose_sha, stats = release.write_reference_poses(
        model,
        poses,
        coordinate_frame_id=frame,
        model_digest=digest,
        ref_names=names,
        query_camera=camera,
    )
    align = loc / "T_align_gravity.json"
    _derive_area_gravity(poses, align, frame, model.num_reg_images())
    fx, fy, cx, cy = camera["params"]
    intrinsics = dict(
        schema_version=1,
        image_width=camera["width"],
        image_height=camera["height"],
        K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        images_are_undistorted=True,
    )
    profile_sha = release.write_json(
        loc / "direct_localizer_profile.json",
        {
            "schema": "direct-deployment-profile/v1",
            "name": site_id,
            "map_scale": stats["map_scale"],
            "intrinsics": intrinsics,
            "reloc": dict(release.FROZEN_RELOC),
            "fast_loop": release.FROZEN_FAST_LOOP,
            "vo": release.FROZEN_VO,
            "dead_reckon": release.FROZEN_DEAD_RECKON,
            "max_jump_u": 1.5,
        },
    )
    (area / "map").mkdir()
    (area / "map.ply").rename(area / "map/map.ply")
    hashes = dict(
        map_ply=release.sha256_file(area / "map/map.ply"),
        localization_bundle=write_bundle(loc, site_id, frame),
        localizer_profile=profile_sha,
        map_reference_poses=pose_sha,
        map_align=release.sha256_file(align),
    )
    profile = {
        "schema_version": 2,
        "site_id": site_id,
        "display_name": display_name,
        "localizer": "direct",
        "localizer_deploy_dir": os.path.relpath(DEPLOY, area),
        "localizer_profile": "localization/direct_localizer_profile.json",
        "map_reference_poses": "localization/reference_poses.json",
        "map_align": "localization/T_align_gravity.json",
        "query_camera": camera,
        "coordinate_frame": dict(
            id=frame,
            convention="glomap",
            horizontal_axes=["x", "z"],
            up_axis="-y",
            handedness="right",
            units="map",
        ),
        "asset_sha256": hashes,
        "hardware_approval": None,
        "flight": dict(
            approved=False,
            coordinate_frame_id=frame,
            route_clearance_approved=False,
            approval_note="Imported GlueMap+EDM for ground localization only.",
            controller=None,
        ),
        "assets": dict(
            map_ply="map/map.ply",
            route_json=None,
            localization_bundle="localization/direct_bundle.json",
            megaloc_cache=None,
            track_landmarks=None,
            poles_json=None,
        ),
    }
    release.write_json(area / "site_profile.json", profile)
    LocalSitePackageProvider(managed).validate_folder(area)
    profile["localizer_deploy_dir"] = os.path.relpath(DEPLOY, managed / site_id)
    release.write_json(area / "site_profile.json", profile)
    return site_id


def _area_site_identity(
    slug: str, area: Path, total_areas: int, base_site_id: str | None
) -> tuple[str, str]:
    digest = release.frame_digest(area / "model")[:8]
    if base_site_id:
        safe_base = _sanitize_slug(base_site_id)
        site_id = safe_base if total_areas == 1 else f"{safe_base}_{area.name}"
    else:
        site_id = f"gluemap_{slug}_{digest}" if total_areas == 1 else f"gluemap_{slug}_{area.name}_{digest}"
    videos = (area / "來源影片.txt").read_text(encoding="utf-8").strip()
    display = f"GlueMap {area.name} ({videos})" if total_areas > 1 else f"GlueMap {slug} ({videos})"
    return site_id, display


def _check_existing_site(managed: Path, area: Path, site_id: str) -> Path:
    from local_site_assets import LocalSitePackageProvider

    dest = managed / site_id
    if not dest.exists() and not dest.is_symlink():
        return dest
    if dest.is_symlink() or not dest.is_dir():
        raise ValueError(f"已有同名檔案，未覆寫 {dest}")
    LocalSitePackageProvider(managed).validate_folder(dest)
    if release.sha256_file(dest / "site_profile.json") != release.sha256_file(
        area / "site_profile.json"
    ):
        raise ValueError(f"既有場域內容不同，未覆寫 {dest}")
    return dest


def install(
    source: Path,
    managed: Path = SITES,
    calibration: Path | None = None,
    *,
    site_id: str | None = None,
) -> list[Path]:
    """Import a GlueMap ZIP or folder into managed DIRECT sites."""
    import tempfile

    configure_paths()
    sys.path.insert(0, str(ROOT / "定位演算法/validation"))
    from boq_extractor import BoQExtractor
    import torch

    managed.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=managed, prefix=".gluemap-") as folder:
        staging = Path(folder)
        slug, model_dir, keyframes_jsonl, images_root = resolve_gluemap_source(source, staging)
        areas = prepare_gluemap_areas(model_dir, keyframes_jsonl, images_root, staging / "areas")
        extractor = BoQExtractor(device="cuda" if torch.cuda.is_available() else "cpu")
        pending: list[tuple[Path, Path]] = []
        for area in areas:
            resolved_id, display_name = _area_site_identity(slug, area, len(areas), site_id)
            print(f"正在建立 {area.name} -> {resolved_id} 的 16,384 維 BoQ 定位索引…", flush=True)
            convert(
                area,
                managed,
                extractor,
                calibration,
                site_id=resolved_id,
                display_name=display_name,
            )
            pending.append((area, _check_existing_site(managed, area, resolved_id)))
        for area, dest in pending:
            if not dest.exists():
                area.rename(dest)
        return [dest for _, dest in pending]


def install_with_progress(
    root,
    archive: Path,
    camera: Path | None,
    *,
    managed: Path = SITES,
    site_id: str | None = None,
):
    from tkinter import ttk

    result: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            result.put(install(archive, managed=managed, calibration=camera, site_id=site_id))
        except Exception as exc:
            result.put(exc)

    root.title("匯入 GlueMap 建圖包")
    root.protocol("WM_DELETE_WINDOW", lambda: None)
    ttk.Label(root, text="正在驗證 GlueMap 地圖與建立 BoQ 定位索引，請稍候…", padding=24).pack()
    bar = ttk.Progressbar(root, mode="indeterminate", length=280)
    bar.pack(padx=20, pady=(0, 20))
    bar.start()
    root.deiconify()
    threading.Thread(target=run).start()

    def poll() -> None:
        if result.empty():
            root.after(150, poll)
        else:
            root.quit()

    root.after(100, poll)
    root.mainloop()
    root.withdraw()
    value = result.get()
    if isinstance(value, Exception):
        raise value
    return value


def explain_failure(exc: Exception) -> str:
    """Format an operator-readable error message for import failures."""
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return "可用記憶體或顯示卡記憶體不足，請關閉其他程式後再試。"
    if isinstance(exc, BadZipFile):
        return "GlueMap 地圖包已損壞，請重新複製完整的場域 .zip。"
    return f"匯入未完成。請確認為 GlueMap 匯出場域、定位環境與 BoQ 權重已安裝。\n{exc}"


def _gui_select_inputs(args: argparse.Namespace) -> bool:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    configure_paths()
    from operator_fonts import configure_tk_ui_fonts

    root = tk.Tk()
    root.withdraw()
    configure_tk_ui_fonts(root)
    path = filedialog.askopenfilename(
        title="選擇 GlueMap 匯出的場域 .zip", filetypes=[("GlueMap 場域壓縮包", "*.zip")]
    )
    if not path:
        return False
    args.archive = Path(path)
    if args.camera is None and messagebox.askyesno(
        "定位相機",
        "定位相機的鏡頭或錄影模式與建圖相機不同嗎？\n選「是」可指定已去畸變的相機 JSON。",
    ):
        camera = filedialog.askopenfilename(
            title="選擇 16:9 已去畸變的 PINHOLE JSON", filetypes=[("相機參數", "*.json")]
        )
        if not camera:
            return False
        args.camera = Path(camera)
    try:
        sites = install_with_progress(
            root, args.archive, args.camera, managed=args.managed, site_id=args.site_id
        )
    except Exception as exc:
        messagebox.showerror("匯入失敗", explain_failure(exc))
        return False
    summary = "\n".join(
        f"• {s.name}（來源影片：{(s / '來源影片.txt').read_text(encoding='utf-8')}）"
        if (s / "來源影片.txt").is_file()
        else f"• {s.name}"
        for s in sites
    )
    messagebox.showinfo("匯入完成", f"已匯入下列 GlueMap 場域（地面定位評估）：\n{summary}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="GlueMap export-site .zip 或場域/run 資料夾")
    parser.add_argument("--camera", type=Path, help="定位相機的 PINHOLE JSON，預設沿用建圖模型相機")
    parser.add_argument("--site-id", help="自訂匯入後的場域 ID（多區時自動加 _area_01 等後綴）")
    parser.add_argument("--managed", type=Path, default=SITES, help="場域安裝目錄（預設 地圖檔/場域）")
    args = parser.parse_args()
    if args.archive is None:
        return 0 if _gui_select_inputs(args) else 1
    try:
        sites = install(args.archive, managed=args.managed, calibration=args.camera, site_id=args.site_id)
    except Exception as exc:
        print(explain_failure(exc), file=sys.stderr)
        return 1
    for site in sites:
        sources = (site / "來源影片.txt").read_text(encoding="utf-8") if (site / "來源影片.txt").is_file() else ""
        print(f"已匯入 {site.name}：{sources}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
