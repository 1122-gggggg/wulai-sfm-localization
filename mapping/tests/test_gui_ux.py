"""Tests for non-engineer UX helpers: failure diagnosis, smart naming, video preflight, prefs, diagnostics, viewer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gui"))

import diagnostics  # noqa: E402
import jobs  # noqa: E402


def test_expand_videos_finds_nested_folder_when_top_level_empty(tmp_path: Path) -> None:
    parent = tmp_path / "flight_day"
    sub = parent / "leg1"
    sub.mkdir(parents=True)
    clip = sub / "a.mp4"
    clip.write_bytes(b"data")
    assert jobs.expand_videos([str(parent)]) == [clip]

    # Direct videos take precedence without pulling unrelated nested backups
    top = parent / "top.mp4"
    top.write_bytes(b"data")
    assert jobs.expand_videos([str(parent)]) == [top]

    empty = tmp_path / "empty_tree"
    (empty / "sub").mkdir(parents=True)
    with pytest.raises(ValueError, match="沒有找到影片"):
        jobs.expand_videos([str(empty)])


def test_suggest_map_name_preserves_date_and_avoids_collisions(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    dated = jobs.suggest_map_name(str(out), "original")
    assert dated.startswith("map_") and len(dated) == len("map_20261204")

    (out / "wulai").mkdir()
    assert jobs.suggest_map_name(str(out), "original", preferred="wulai") == "wulai_2"
    (out / "wulai_2").mkdir()
    assert jobs.suggest_map_name(str(out), "original", preferred="wulai_2") == "wulai_3"

    # Pure Chinese name in original engine falls back to clean dated ASCII name instead of "site"
    zh = jobs.suggest_map_name(str(out), "original", preferred="烏來河段")
    assert zh.startswith("map_") and zh != "site"


def test_name_normalization_warning_for_non_ascii_and_symbols() -> None:
    warn_zh = jobs.name_normalization_warning("烏來第一段", "original")
    assert warn_zh and "site" in warn_zh
    warn_space = jobs.name_normalization_warning("wulai 01", "original")
    assert warn_space and "wulai_01" in warn_space
    assert jobs.name_normalization_warning("wulai_01", "original") is None
    assert jobs.name_normalization_warning("site", "original") is None


def test_camera_profile_summary_and_disk_free(tmp_path: Path) -> None:
    summary = jobs.camera_profile_summary(jobs.BUILTIN_CAMERA_PROFILE)
    assert "1280×720" in summary
    broken = tmp_path / "broken.json"
    broken.write_text("{bad", encoding="utf-8")
    assert jobs.camera_profile_summary(broken) == "broken"

    free = jobs.disk_free_gib(str(tmp_path / "not_created_yet" / "sub"))
    assert free is not None and free >= 0.0


def test_video_camera_compatibility_checks() -> None:
    # Mismatched 4:3 video against 16:9 ANAFI profile + mixed resolutions + unreadable + short
    inspection = {
        "count": 3,
        "total_bytes": 1000,
        "total_duration": 3.2,
        "resolutions": [(1280, 720), (1600, 1200)],
        "unreadable": ["bad.mp4"],
        "videos": [
            {"name": "ok.mp4", "width": 1280, "height": 720, "duration": 2.0, "unreadable": False},
            {"name": "four_three.mp4", "width": 1600, "height": 1200, "duration": 1.2, "unreadable": False},
            {"name": "bad.mp4", "width": None, "height": None, "duration": None, "unreadable": True},
        ],
    }
    warnings = jobs.check_video_camera_compatibility(inspection, str(jobs.BUILTIN_CAMERA_PROFILE))
    joined = "\n".join(w["message"] for w in warnings)
    assert "bad.mp4" in joined
    assert "多種解析度" in joined
    assert "畫面比例" in joined and "four_three.mp4" in joined
    assert "總長度" in joined

    clean = {
        "count": 1, "total_bytes": 5000, "total_duration": 45.0,
        "resolutions": [(1920, 1080)], "unreadable": [],
        "videos": [{"name": "ok.mp4", "width": 1920, "height": 1080, "duration": 45.0, "unreadable": False}],
    }
    assert jobs.check_video_camera_compatibility(clean, str(jobs.BUILTIN_CAMERA_PROFILE)) == []


def test_map_quality_summary_good_warn_and_disconnected(tmp_path: Path) -> None:
    site = tmp_path / "site_good"
    site.mkdir()
    (site / "map_report.json").write_text(json.dumps({
        "images_registered": 100, "images_total": 100, "points3D": 50000,
        "connected": True, "video_components": [["v1", "v2"]],
    }), encoding="utf-8")
    job = {"kind": "map", "engine": "original", "status": "done", "result_dir": str(site)}
    good = jobs.map_quality_summary(job)
    assert good is not None and good["level"] == "good" and "100/100" in good["detail"]

    (site / "map_report.json").write_text(json.dumps({
        "images_registered": 100, "images_total": 100, "points3D": 50000,
        "connected": False, "video_components": [["v1"], ["v2"]],
    }), encoding="utf-8")
    bad = jobs.map_quality_summary(job)
    assert bad is not None and bad["level"] == "bad" and "2 個" in bad["headline"]

    (site / "map_report.json").write_text(json.dumps({
        "images_registered": 100, "images_total": 100, "connected": True,
        "export_problem": "camera right axes not horizontal enough (p95 8.19 deg)",
    }), encoding="utf-8")
    tilted = jobs.map_quality_summary(job)
    assert tilted is not None and tilted["level"] == "warn" and "無法匯出" in tilted["headline"]

    moge = tmp_path / "moge_approx"
    moge.mkdir()
    (moge / "pipeline_receipt.json").write_text(json.dumps({"calibration_source": "APPROXIMATE_FOV"}), encoding="utf-8")
    moge_summary = jobs.map_quality_summary({"kind": "map", "engine": "moge3", "status": "done", "result_dir": str(moge)})
    assert moge_summary is not None and moge_summary["level"] == "warn" and moge_summary["approximate_calibration"]


@pytest.mark.parametrize(
    ("job", "log", "expected_title", "can_resume"),
    [
        ({"id": "j1", "kind": "map", "engine": "moge3", "status": "stopped"}, "", "手動停止", True),
        ({"id": "j2", "kind": "map", "engine": "moge3", "status": "interrupted"}, "", "尚未完成", True),
        ({"id": "j3", "kind": "map", "engine": "moge3", "status": "failed", "exit_code": 1},
         "RuntimeError: CUDA out of memory", "顯示卡記憶體不足", True),
        ({"id": "j4", "kind": "map", "engine": "original", "status": "failed", "exit_code": 3},
         "not enough free disk in /out", "硬碟剩餘空間不足", True),
        ({"id": "j5", "kind": "map", "engine": "original", "status": "failed", "exit_code": 137},
         "Killed", "電腦記憶體（RAM）不足", True),
        ({"id": "j6", "kind": "map", "engine": "original", "status": "failed", "exit_code": 2},
         "these videos do not match the calibration's aspect ratio", "畫面比例", False),
        ({"id": "j7", "kind": "map", "engine": "original", "status": "failed", "exit_code": 2},
         "no video passed screening", "未通過自動篩選", False),
        ({"id": "j8", "kind": "map", "engine": "original", "status": "failed", "exit_code": 5},
         "done", "未完全接通", False),
        ({"id": "j9", "kind": "map", "engine": "moge3", "status": "failed", "exit_code": 3},
         "MoGe-3 toolkit not set up", "尚未就緒", False),
    ],
)
def test_diagnose_failure_covers_common_operator_scenarios(
    tmp_path: Path, monkeypatch, job: dict, log: str, expected_title: str, can_resume: bool
) -> None:
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    result = jobs.diagnose_failure(job, log_tail=log)
    assert expected_title in result["title"]
    assert result["can_resume"] is can_resume
    assert result["steps"]


def test_support_report_and_friendly_resume_plan(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    jdir = jobs.job_dir("job42")
    jdir.mkdir(parents=True)
    (jdir / "log.txt").write_text("step 1\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
    job = {"id": "job42", "kind": "map", "engine": "original", "status": "failed",
           "exit_code": 1, "name": "river_a", "result_dir": str(tmp_path / "out")}
    report = jobs.build_support_report(job)
    assert "river_a" in report and "顯示卡記憶體不足" in report and "CUDA out of memory" in report

    friendly = dict(jobs.resume_plan_friendly(job))
    assert "擷取關鍵畫面" in friendly and "3D 地圖運算" in friendly


def test_ui_prefs_round_trip_and_corrupt_recovery(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert jobs.load_ui_prefs() == {}
    jobs.save_ui_prefs({"engine": "moge3", "out_dir": "/data/maps"})
    assert jobs.load_ui_prefs() == {"engine": "moge3", "out_dir": "/data/maps"}
    jobs.ui_prefs_path().write_text("{corrupt", encoding="utf-8")
    assert jobs.load_ui_prefs() == {}


def test_wsl_open_command_builds_explorer_and_start(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "maps"
    folder.mkdir()
    f = folder / "report.md"
    f.write_text("hi", encoding="utf-8")

    monkeypatch.setattr(jobs, "is_wsl", lambda: False)
    assert jobs.wsl_open_command(folder) is None

    monkeypatch.setattr(jobs, "is_wsl", lambda: True)
    monkeypatch.setattr(jobs.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        jobs.subprocess, "run",
        lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout=r"\\wsl.localhost\Ubuntu\tmp\x" + "\n"),
    )
    assert jobs.wsl_open_command(folder) == ["explorer.exe", r"\\wsl.localhost\Ubuntu\tmp\x"]
    assert jobs.wsl_open_command(f) == ["cmd.exe", "/c", "start", "", r"\\wsl.localhost\Ubuntu\tmp\x"]


def test_diagnostics_importable_and_structured() -> None:
    data = diagnostics.diagnose_items()
    assert isinstance(data["passed"], bool)
    assert data["summary"] and data["report_text"]
    labels = {item["label"] for item in data["items"]}
    assert "Python 版本" in labels and "3D 點雲顯示元件" in labels
    assert all(item["status"] in ("ok", "warn", "fail") for item in data["items"])


def test_viewer_beginner_presets_zoom_and_pan_mode() -> None:
    src = (ROOT / "gui" / "app.py").read_text(encoding="utf-8")
    start = src.index("class MapViewer:")
    end = src.index("class MapViewerWindow")
    ns = {
        "np": np, "jobs": jobs,
        "Gdk": types.SimpleNamespace(ScrollDirection=types.SimpleNamespace(UP=0, DOWN=1, SMOOTH=2, LEFT=3)),
        "GdkPixbuf": types.SimpleNamespace(), "Gtk": types.SimpleNamespace(),
        "GLib": types.SimpleNamespace(), "VIEWER_HEIGHT": 270, "Path": Path,
    }
    exec(src[start:end], ns)  # noqa: S102
    viewer = ns["MapViewer"].__new__(ns["MapViewer"])
    viewer.points = np.array([[0.0, 0.0, 0.0], [10.0, 5.0, 10.0]])
    viewer.colors = np.full((2, 3), 200, dtype=np.uint8)
    viewer.total = 2
    viewer.initial_center = np.array([5.0, 2.5, 5.0])
    viewer.center = viewer.initial_center.copy()
    viewer.span = np.array([10.0, 5.0, 10.0])
    viewer.fit_span = 10.0
    viewer.outlier_ratio = 0.0
    viewer.yaw, viewer.pitch, viewer.dist = 0.7, 0.45, 17.0
    viewer.pan_x, viewer.pan_y = 12.0, -8.0
    viewer.pan_mode = False
    viewer.point_size = 2
    viewer._drag_last = {}
    viewer.on_change = None
    viewer.render = lambda: None

    viewer.set_preset("top")
    assert viewer.pan_x == 0.0 and viewer.pan_y == 0.0
    assert abs(viewer.pitch - np.pi / 2.0) < 1e-6

    before = viewer.dist
    viewer.zoom_by(0.8)
    assert viewer.dist < before

    # Left-drag with pan_mode=True pans instead of rotating
    viewer.pan_mode = True
    yaw_before = viewer.yaw
    g = object()
    viewer.on_drag_begin(g, 0.0, 0.0)
    viewer.on_drag_update(g, 25.0, -15.0, False)
    assert viewer.yaw == yaw_before
    assert viewer.pan_x == 25.0 and viewer.pan_y == -15.0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_only_a_plain_1280x720_shaped_camera_may_also_localize(tmp_path: Path) -> None:
    (tmp_path / "acam").mkdir()
    base = {"K": [[2000, 0, 960], [0, 2000, 540], [0, 0, 1]], "images_are_undistorted": True}
    lens = {"raw_lens": {"K": base["K"], "distortion": [0.0] * 5}}
    for size, extra, expected in (((1920, 1080), {}, "ask"), ((4000, 3000), {}, "anafi"), ((1920, 1080), lens, "anafi")):
        (tmp_path / "acam/intrinsics.json").write_text(json.dumps(
            {**base, **extra, "image_width": size[0], "image_height": size[1]}), encoding="utf-8")
        assert jobs.export_camera_choice(tmp_path) == expected


def test_failed_export_is_not_reported_as_a_broken_installation() -> None:
    job = {"id": "e1", "kind": "export", "status": "failed", "exit_code": 3}
    diag = jobs.diagnose_failure(job, "export-site failed: the map was filmed by different cameras")
    assert "安裝.sh" not in " ".join(diag["steps"])
    assert "different cameras" in diag["snippet"]


def test_phone_video_held_upright_is_reported_upright(tmp_path: Path) -> None:
    flat, upright = tmp_path / "flat.mp4", tmp_path / "upright.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=1",
                    "-c:v", "libx264", str(flat)], check=True)  # H.264 frames carry side data of their own
    rotate = (["-metadata:s:v:0", "rotate=90"], ["-display_rotation", "90"])  # before and after FFmpeg 6
    for before, after in ((rotate[1], []), ([], rotate[0])):
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", *before, "-i", str(flat), "-c", "copy", *after,
                               str(upright)], capture_output=True)
        if done.returncode == 0:
            break
    sizes = [(m["width"], m["height"]) for m in map(jobs._probe_video_meta, (flat, upright))]
    assert sizes == [(320, 180), (180, 320)]
