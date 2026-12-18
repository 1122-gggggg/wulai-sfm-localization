"""Import a data-only ACAM ZIP into the local DIRECT site library, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

import build_direct_site_release as release

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / release.DEPLOY_PACKAGE_ORIGINAL
SITES = ROOT / "地圖檔/場域"


def configure_paths():
    for path in (DEPLOY, ROOT / "控制介面程式", ROOT / "控制介面程式/operator_interface"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


IMAGE = r"v[0-9]{3}/[0-9]{8}\.jpg"
ALLOWED = re.compile(
    r"area_[0-9]{2,3}/(?:images/"
    + IMAGE
    + r"|model/(?:cameras|images|points3D|rigs|frames)\.bin|map\.ply|landmarks\.npz)"
)


def unpack(archive: Path, staging: Path):
    """Never execute code, follow links or extract arbitrary names from a map."""
    with ZipFile(archive) as z:
        entries = z.infolist()
        if (
            len(entries) > 5000
            or len(set(z.namelist())) != len(entries)
            or sum(i.file_size for i in entries) > 4 * 1024**3
        ):
            raise ValueError("地圖包檔案重複或超過大小上限。")
        if (
            "manifest.json" not in z.namelist()
            or z.getinfo("manifest.json").file_size > 4 * 1024**2
        ):
            raise ValueError("找不到正確的地圖清單，請選擇建圖完成的 map.zip。")
        manifest = json.loads(z.read("manifest.json"))
        if not isinstance(manifest, dict) or manifest.get("schema") != "acam-portable/v1":
            raise ValueError("無法辨認地圖包版本，請更新定位程式。")
        files = manifest["files"]
        if (
            not isinstance(files, dict)
            or set(files) != set(z.namelist()) - {"manifest.json"}
            or not files
        ):
            raise ValueError("地圖包不完整，請重新複製。")
        if shutil.disk_usage(staging).free < sum(i.file_size for i in entries) + 256 * 1024**2:
            raise OSError("磁碟空間不足，請先清出空間再匯入。")
        for name, digest in files.items():
            if not ALLOWED.fullmatch(name):
                raise ValueError("地圖包內含不允許的檔名。")
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if release.sha256_file(target) != digest:
                raise ValueError(f"地圖校驗失敗，請重新複製。檔案 {name}")
    return validate_areas(staging, manifest["report"])


def validate_areas(staging, report):
    areas = sorted(staging.iterdir())
    declared = report["areas"]
    if [a["id"] for a in declared] != [p.name for p in areas]:
        raise ValueError("區域清單與地圖包不符，請重新複製。")
    videos = report["videos"]
    for area, info in zip(areas, declared):
        sources = sorted({p.name for p in (area / "images").iterdir()})
        if not sources or sorted(info["sources"]) != sources:
            raise ValueError("影片編號與區域不符，請重新複製地圖包。")
        names = []
        for source in sources:
            index = int(source[1:]) - 1
            if not 0 <= index < len(videos) or not isinstance(videos[index], str):
                raise ValueError("地圖內的影片清單不完整。")
            names.append(" ".join(Path(videos[index]).name.split()))
        (area / "來源影片.txt").write_text("、".join(names), encoding="utf-8")
        if (
            not all((area / "model" / n).is_file() for n in release.MODEL_BINS)
            or not (area / "map.ply").is_file()
        ):
            raise ValueError("缺少定位模型或點雲，請重新建圖。")
    return areas


def camera_for_stream(camera, calibration=None):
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
    fx, fy, cx, cy = (
        k[0, 0] * width / w,
        k[1, 1] * height / h,
        k[0, 2] * width / w,
        k[1, 2] * height / h,
    )
    return dict(model="PINHOLE", width=width, height=height, params=[fx, fy, cx, cy])


def generate_bank(area, model, extractor, loc):
    images = area / "keyframes/images"
    images.parent.mkdir()
    (area / "images").rename(images)
    names = sorted(im.name for im in model.images.values())
    if (
        not names
        or any(not re.fullmatch(IMAGE, n) for n in names)
        or set(names) != {p.relative_to(images).as_posix() for p in images.rglob("*.jpg")}
    ):
        raise ValueError("參考影像與立體模型不一致。")
    with (
        (images.parent / "keyframes.jsonl").open("w", encoding="utf-8") as frames,
        (loc / "reference_manifest.jsonl").open("w", encoding="utf-8") as refs,
    ):
        for name in names:
            print(
                json.dumps(
                    dict(
                        output_name=name,
                        video_id=name.split("/")[0],
                        image_sha256=release.sha256_file(images / name),
                    )
                ),
                file=frames,
            )
            print(
                json.dumps(
                    dict(
                        image_name=name, observations=model.find_image_with_name(name).num_points3D
                    )
                ),
                file=refs,
            )
    bank = extractor.extract_bank([images / name for name in names], batch_size=4)
    np.save(loc / "boq_references_sideview.npy", bank, allow_pickle=False)
    release.write_json(loc / "boq_references_sideview.names.json", names)
    return names


def write_bundle(loc, identity, frame):
    files = [f"../model/{name}" for name in release.MODEL_BINS] + [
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
            "model_sha256": {
                n: release.sha256_file(loc.parent / "model" / n) for n in release.MODEL_BINS
            },
            "files": [
                dict(
                    path=n, sha256=release.sha256_file(loc / n), size_bytes=(loc / n).stat().st_size
                )
                for n in files
            ],
        },
    )


def convert(area, managed, extractor, calibration):
    import pycolmap
    from local_site_assets import LocalSitePackageProvider

    model = pycolmap.Reconstruction(area / "model")
    if model.num_reg_images() < 100:
        raise ValueError(
            f"{area.name} 只有 {model.num_reg_images()} 張有效畫面。請更新建圖程式、補拍更多沿途景物後重新建圖。"
        )
    digest = release.frame_digest(area / "model")
    camera = camera_for_stream(model.camera(min(model.cameras.keys())), calibration)
    suffix = hashlib.sha256(json.dumps(camera, sort_keys=True).encode()).hexdigest()[:8]
    site_id = f"acam_{digest[:12]}_{suffix}"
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
    release.derive_gravity(poses, align, frame)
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
            # Five views give sparse SIFT landmarks more chances to support EDM lifts.
            # Preserve the production PnP, coverage, and error acceptance thresholds.
            "reloc": dict(release.FROZEN_RELOC, top_k=5),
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
        "display_name": f"建圖 {area.name} · {digest[:8]}",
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
            approval_note="Imported for ground localization only.",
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


def install(archive, managed=SITES, calibration=None):
    configure_paths()
    from boq_extractor import BoQExtractor
    import torch
    from local_site_assets import LocalSitePackageProvider

    managed.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=managed, prefix=".acam-") as folder:
        areas = unpack(archive, Path(folder))
        extractor = BoQExtractor(device="cuda" if torch.cuda.is_available() else "cpu")
        pending = []
        for area in areas:
            print(f"正在建立 {area.name} 的定位索引…", flush=True)
            site_id = convert(area, managed, extractor, calibration)
            dest = managed / site_id
            if dest.is_symlink() or dest.exists():
                if dest.is_symlink() or not dest.is_dir():
                    raise ValueError(f"已有同名檔案，未覆寫 {dest}")
                LocalSitePackageProvider(managed).validate_folder(dest)
                if release.sha256_file(dest / "site_profile.json") != release.sha256_file(
                    area / "site_profile.json"
                ):
                    raise ValueError(f"既有場域內容不同，未覆寫 {dest}")
            pending.append((area, dest))
        for area, dest in pending:
            if not dest.exists():
                area.rename(dest)
        return [dest for _, dest in pending]


def install_with_progress(root, archive, camera):
    from tkinter import ttk

    result = queue.Queue()

    def run():
        try:
            result.put(install(archive, calibration=camera))
        except Exception as exc:
            result.put(exc)

    root.title("匯入建圖包")
    root.protocol("WM_DELETE_WINDOW", lambda: None)
    ttk.Label(root, text="正在驗證地圖與建立定位索引，請稍候…", padding=24).pack()
    bar = ttk.Progressbar(root, mode="indeterminate", length=280)
    bar.pack(padx=20, pady=(0, 20))
    bar.start()
    root.deiconify()
    threading.Thread(target=run).start()

    def poll():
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


def explain_failure(e):
    if isinstance(e, MemoryError) or "out of memory" in str(e).lower():
        message = "可用記憶體或顯示卡記憶體不足，請關閉其他程式後再試。"
    elif isinstance(e, BadZipFile):
        message = "地圖包已損壞，請重新複製完整的 map.zip。"
    else:
        message = f"匯入未完成。請確認 ZIP 完整、定位環境與 BoQ 權重已安裝。\n{e}"
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    parser.add_argument(
        "--camera", type=Path, help="定位相機的 PINHOLE JSON，預設使用該區第一台相機"
    )
    args = parser.parse_args()
    gui = args.archive is None
    if gui:
        import tkinter as tk
        from tkinter import filedialog, messagebox

        configure_paths()
        from operator_fonts import configure_tk_ui_fonts

        root = tk.Tk()
        root.withdraw()
        configure_tk_ui_fonts(root)
        path = filedialog.askopenfilename(
            title="選擇建圖完成的 map.zip", filetypes=[("地圖壓縮包", "*.zip")]
        )
        if not path:
            return 0
        args.archive = Path(path)
        if messagebox.askyesno(
            "定位相機",
            "定位相機的鏡頭或錄影模式與各區第一支影片不同嗎？\n選「是」可指定已去畸變的相機 JSON。",
        ):
            path = filedialog.askopenfilename(
                title="選擇定位相機設定", filetypes=[("相機設定", "*.json")]
            )
            if not path:
                return 0
            args.camera = Path(path)
    try:
        if gui:
            sites = install_with_progress(root, args.archive, args.camera)
        else:
            sites = install(args.archive, calibration=args.camera)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        BadZipFile,
        ImportError,
        MemoryError,
    ) as e:
        message = explain_failure(e)
        print(message, file=sys.stderr)
        if gui:
            messagebox.showerror("匯入失敗", message)
        return 1
    labels = [
        json.loads((p / "site_profile.json").read_text(encoding="utf-8"))["display_name"]
        + "　"
        + (p / "來源影片.txt").read_text(encoding="utf-8")
        for p in sites
    ]
    text = "完成。請在定位系統依拍攝區域選擇下列場域，座標各自獨立。\n" + "\n".join(labels)
    print(text)
    if gui:
        messagebox.showinfo("匯入完成", text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
