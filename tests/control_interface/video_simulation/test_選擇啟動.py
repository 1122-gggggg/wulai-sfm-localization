from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "控制介面程式"
    / "影片模擬串流"
    / "選擇啟動.py"
)
SPEC = importlib.util.spec_from_file_location("simulator_selector", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


ROOT = SCRIPT.parents[2]
RIVER_MAP = (
    ROOT
    / "地圖檔/場域/river_site/releases"
    / "river_gluemap_all8_direct_20260908/map/map.ply"
)
RIVER_PROFILE = ROOT / "地圖檔/場域/river_site/site_profile.json"


@pytest.mark.skipif(not RIVER_MAP.is_file(), reason="requires private river site bundle")
def test_map_selection_resolves_the_matching_profile(tmp_path: Path) -> None:
    video_path = tmp_path / "test.mp4"
    video_path.write_bytes(b"test-video")
    profile_path, map_path, _video = MODULE.select_inputs(
        ROOT,
        map_path=RIVER_MAP,
        video_path=video_path,
        mode=MODULE.MODE_LOCALIZE,
    )
    assert profile_path == RIVER_PROFILE.resolve()
    assert map_path == RIVER_MAP.resolve()


def test_unknown_map_fails_closed(tmp_path: Path) -> None:
    unknown_map = tmp_path / "unknown.ply"
    unknown_map.write_bytes(b"ply\nend_header\n")
    with pytest.raises(MODULE.SelectionError, match="找不到與此 PLY"):
        MODULE.profile_for_map(ROOT, unknown_map)


def test_python_executable_preserves_venv_symlink(tmp_path: Path, monkeypatch) -> None:
    venv_python = tmp_path / ".venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(Path(MODULE.sys.executable).resolve())
    monkeypatch.setenv("SFM_UI_PYTHON", str(venv_python))

    assert MODULE.python_executable() == venv_python
    assert MODULE.python_executable() != venv_python.resolve()


def _profile(tmp_path: Path, name: str, workmap, map_sha: str = "m") -> SimpleNamespace:
    runtime = tmp_path / f"{name}.json"
    body = {} if workmap is None else {"online_workmap": {"enabled": workmap}}
    runtime.write_text(json.dumps(body), encoding="utf-8")
    return SimpleNamespace(
        localizer_profile=runtime, asset_sha256=SimpleNamespace(map_ply=map_sha)
    )


def test_profile_mode_follows_the_bound_runtime_profile(tmp_path: Path) -> None:
    assert MODULE.profile_mode(_profile(tmp_path, "a", None)) == MODULE.MODE_LOCALIZE
    assert MODULE.profile_mode(_profile(tmp_path, "b", False)) == MODULE.MODE_LOCALIZE
    assert MODULE.profile_mode(_profile(tmp_path, "c", True)) == MODULE.MODE_EXPAND


def test_expansion_mode_swaps_only_to_a_package_on_the_same_map(
    tmp_path: Path, monkeypatch
) -> None:
    pure = _profile(tmp_path, "pure", None, "map-1")
    other = (tmp_path / "other.json", _profile(tmp_path, "other", True, "map-2"))
    same = (tmp_path / "same.json", _profile(tmp_path, "same", True, "map-1"))
    monkeypatch.setattr(MODULE, "discover_expansion_profiles", lambda _root: [other, same])
    pure_path = tmp_path / "pure_profile.json"
    assert (
        MODULE.resolve_mode_profile(
            tmp_path, pure_path, pure, MODULE.MODE_EXPAND, explicit=False
        )
        == same
    )
    assert MODULE.resolve_mode_profile(
        tmp_path, pure_path, pure, MODULE.MODE_LOCALIZE, explicit=False
    ) == (pure_path, pure)


def test_expansion_without_a_matching_package_fails_closed(
    tmp_path: Path, monkeypatch
) -> None:
    pure = _profile(tmp_path, "pure", None, "map-1")
    other = (tmp_path / "other.json", _profile(tmp_path, "other", True, "map-2"))
    monkeypatch.setattr(MODULE, "discover_expansion_profiles", lambda _root: [other])
    path = tmp_path / "p.json"
    with pytest.raises(MODULE.SelectionError, match="沒有對應的定位＋擴圖場域包"):
        MODULE.resolve_mode_profile(tmp_path, path, pure, MODULE.MODE_EXPAND, explicit=False)
    # The dialog must receive the reason so the expansion choice is shown as blocked.
    asked: dict[str, str | None] = {}

    def choose(*, expand_blocked):
        asked["blocked"] = expand_blocked
        return MODULE.MODE_LOCALIZE

    monkeypatch.setattr(MODULE, "choose_mode", choose)
    assert MODULE.resolve_mode_profile(tmp_path, path, pure, None, explicit=False) == (path, pure)
    assert "沒有對應的定位＋擴圖場域包" in str(asked["blocked"])


def test_explicit_profile_is_never_swapped_and_conflicting_mode_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    pure = _profile(tmp_path, "pure", None, "map-1")
    expansion = _profile(tmp_path, "exp", True, "map-1")
    monkeypatch.setattr(
        MODULE, "choose_mode", lambda **_kw: pytest.fail("explicit profile must not prompt")
    )
    path = tmp_path / "p.json"
    assert MODULE.resolve_mode_profile(tmp_path, path, pure, None, explicit=True) == (path, pure)
    assert MODULE.resolve_mode_profile(tmp_path, path, expansion, None, explicit=False) == (
        path,
        expansion,
    )
    with pytest.raises(MODULE.SelectionError, match="衝突"):
        MODULE.resolve_mode_profile(
            tmp_path, path, expansion, MODULE.MODE_LOCALIZE, explicit=True
        )
    with pytest.raises(MODULE.SelectionError, match="衝突"):
        MODULE.resolve_mode_profile(tmp_path, path, pure, MODULE.MODE_EXPAND, explicit=True)


EXPANSION_RELEASE = (
    ROOT
    / "地圖檔/場域/river_site/releases"
    / "river_gluemap_all8_online_ui_20260929/site_profile.json"
)


@pytest.mark.skipif(
    not (EXPANSION_RELEASE.is_file() and RIVER_MAP.is_file()),
    reason="requires private river site bundle and the expansion release",
)
def test_real_river_map_pairs_with_the_expansion_release(tmp_path: Path) -> None:
    video_path = tmp_path / "test.mp4"
    video_path.write_bytes(b"test-video")
    profile_path, _map, _video = MODULE.select_inputs(
        ROOT, map_path=RIVER_MAP, video_path=video_path, mode=MODULE.MODE_EXPAND
    )
    assert profile_path == EXPANSION_RELEASE.resolve()


def _installed(tmp_path: Path, monkeypatch, *site_ids: str) -> list[Path]:
    """A workspace holding these maps, without real map assets."""
    profiles = {}
    for site_id in site_ids:
        path = tmp_path / "地圖檔/場域" / site_id / "site_profile.json"
        profiles[path] = SimpleNamespace(
            site_id=site_id, display_name=site_id, map_ply=path.with_name("map.ply"),
            localizer_profile=None, asset_sha256=SimpleNamespace(map_ply=site_id),
        )
    monkeypatch.setattr(MODULE, "discover_profiles", lambda _root: list(profiles.items()))
    monkeypatch.setattr(MODULE, "discover_expansion_profiles", lambda _root: [])
    monkeypatch.setattr(MODULE, "load_profile", profiles.__getitem__)
    videos = tmp_path / "模擬器/測試影片"
    videos.mkdir(parents=True)
    (videos / "demo.mp4").write_bytes(b"video")
    return list(profiles)


def test_single_installed_map_is_still_listed_so_a_zip_can_be_imported(tmp_path, monkeypatch) -> None:
    (profile,) = _installed(tmp_path, monkeypatch, "demo_20261223")
    listed: list[list[Path]] = []

    def choose(_root, profiles):
        listed.append([path for path, _profile in profiles])
        return profile

    monkeypatch.setattr(MODULE, "choose_site", choose)
    selected, _map, video = MODULE.select_inputs(tmp_path)
    assert listed == [[profile]]
    assert (selected, video.name) == (profile, "demo.mp4")


def test_other_maps_never_replay_the_demo_clip(tmp_path, monkeypatch) -> None:
    _demo, own = _installed(tmp_path, monkeypatch, "demo_20261223", "own_site")
    recording = tmp_path / "own.mp4"
    recording.write_bytes(b"video")
    monkeypatch.setattr(MODULE, "choose_site", lambda _root, _profiles: own)
    monkeypatch.setattr(MODULE, "choose_file", lambda *_args, **_kwargs: recording)
    selected, _map, video = MODULE.select_inputs(tmp_path)
    assert (selected, video) == (own, recording)


def test_importing_a_broken_zip_reports_the_file(tmp_path: Path) -> None:
    archive = tmp_path / "broken.zip"
    archive.write_bytes(b"not a zip")
    with pytest.raises(MODULE.SelectionError, match="broken.zip"):
        MODULE.import_site_zip(ROOT, archive)


def test_ctrl_c_lets_the_operator_window_finish_its_landing(tmp_path: Path) -> None:
    launcher = tmp_path / "控制介面程式/影片模擬串流/啟動.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, signal, sys, time\n"
        "def land(*_):\n"
        "    time.sleep(1.0)\n"
        "    pathlib.Path('landed').touch()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, land)\n"
        "pathlib.Path('ready').touch()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    code = (
        "import importlib.util, pathlib, sys\n"
        "spec = importlib.util.spec_from_file_location('selector', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "root = pathlib.Path(sys.argv[2])\n"
        "module.launch(root, root / 'profile.json', root / 'video.mp4', dry_run=False)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(SCRIPT), str(tmp_path)], start_new_session=True
    )
    deadline = time.monotonic() + 20
    while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGINT)  # what Ctrl-C in the terminal does
    assert process.wait(timeout=20) == 0
    assert (tmp_path / "landed").exists()


@pytest.mark.parametrize(("matches", "expected"), [(0, MODULE.MODE_LOCALIZE), (1, None), (2, None)])
def test_mode_is_only_assumed_when_no_expansion_package_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matches: int, expected: str | None
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    profile = SimpleNamespace(
        site_id="a", map_ply=tmp_path / "map.ply", asset_sha256=SimpleNamespace(map_ply="same")
    )
    path = tmp_path / "site_profile.json"
    seen: list[str | None] = []
    monkeypatch.setattr(MODULE, "choose_site", lambda _root, _profiles: path)
    monkeypatch.setattr(MODULE, "discover_profiles", lambda _root: [(path, profile)])
    monkeypatch.setattr(MODULE, "discover_expansion_profiles", lambda _root: [(path, profile)] * matches)
    monkeypatch.setattr(MODULE, "load_profile", lambda _path: profile)

    def resolve(_root, selected, chosen, mode, *, explicit):
        seen.append(mode)
        return selected, chosen

    monkeypatch.setattr(MODULE, "resolve_mode_profile", resolve)
    MODULE.select_inputs(tmp_path, video_path=video)
    assert seen == [expected]
