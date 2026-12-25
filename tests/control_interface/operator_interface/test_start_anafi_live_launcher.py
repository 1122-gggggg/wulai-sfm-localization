from __future__ import annotations

import os
import hashlib
import json
import shutil
import signal
import subprocess
import shlex
import sys
import time
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "控制介面程式"
    / "operator_interface"
    / "start_anafi_live.sh"
)
APP = SCRIPT.with_name("flight_operator_app.py")
PACKAGE_MANIFEST_TOOL = SCRIPT.parents[2] / "tools" / "package_manifest.py"
# The launcher accepts a remote-style display as given, so these tests do not
# depend on a local X server (hosted CI has none).
HEADLESS_DISPLAY = "launcher-test.invalid:0"
LAUNCH_ENV = {
    "CTRL",
    "DISPLAY",
    "IP",
    "LOC_BENCH",
    "LOC_BENCH_TRACK",
    "LOC_EVERY_N",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
    "OPENBLAS_NUM_THREADS",
    "SFM_DISTANCE_GEOFENCE",
    "SFM_LAUNCH_DRY_RUN",
    "SFM_LOCALIZER_PYTHON",
    "SFM_MISSION_SELECTION",
    "SFM_MAX_ALTITUDE_M",
    "SFM_MAX_DISTANCE_M",
    "SFM_MAX_PERFORMANCE",
    "SFM_CPU_THREADS",
    "SFM_SITE_PROFILE",
    "SFM_SKIP_LIVE_PREFLIGHT",
    "SFM_MISSION_SELECTION",
    "SFM_UI_PYTHON",
    "VENV",
    "WAYLAND_DISPLAY",
}


def run_launcher(*args: str, **overrides: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in LAUNCH_ENV:
        env.pop(name, None)
    env.update({
        "DISPLAY": HEADLESS_DISPLAY,
        "SFM_LAUNCH_DRY_RUN": "1",
        "SFM_UI_PYTHON": sys.executable,
        "SFM_MISSION_SELECTION": "offline-shell-fixture",
        **overrides,
    })
    return subprocess.run(
        [str(SCRIPT), *args],
        cwd=SCRIPT.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def test_app_help_formats_percent_literals() -> None:
    # argparse wraps help text to the terminal width, so pin COLUMNS: at 100/110/120
    # columns the phrase straddles a line break and a width-sensitive assertion fails
    # even though the `%%` escaping is correct.
    result = subprocess.run(
        [sys.executable, str(APP), "--help"],
        cwd=SCRIPT.parent,
        env={**os.environ, "COLUMNS": "200"},
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "at 95% of the confirmed limit" in result.stdout
    assert "95%%" not in result.stdout


def test_launcher_help_exits_before_live_setup() -> None:
    result = run_launcher("--help")

    assert result.returncode == 0, result.stderr
    assert "只會啟動 real-flight Olympe 介面" in result.stdout
    assert "sustained CPU thread budget" not in result.stdout

def test_live_launcher_invokes_runtime_preflight_without_video(tmp_path: Path) -> None:
    call_log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    write_executable(fake_python, 'printf \'%s\\n\' "$*" >> "$CALL_LOG"\n')
    profile = SCRIPT.parents[2] / "site-profile.json"

    result = run_launcher(
        CALL_LOG=str(call_log),
        SFM_LAUNCH_DRY_RUN="0",
        SFM_MAX_PERFORMANCE="0",
        SFM_SITE_PROFILE=str(profile),
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 0, result.stderr
    calls = [shlex.split(line) for line in call_log.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0] == [
        str(SCRIPT.parents[2] / "tools/simulator_preflight.py"),
        "--workspace-root", str(SCRIPT.parents[2]),
        "--site-profile", str(profile),
        "--check-runtime", "--full-runtime",
    ]
    assert calls[1][:4] == ["-u", str(APP), "--interface", "real-flight"]



def write_executable(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)


def make_fake_portable_package(tmp_path: Path) -> Path:
    package = tmp_path / "portable package with spaces"
    for relative in (
        Path("控制介面程式/operator_interface/start_anafi_live.sh"),
        Path("控制介面程式/真機串流/啟動.sh"),
        Path("控制介面程式/launch_mission.py"),
        Path("控制介面程式/last_mission_memory.py"),
        Path("控制介面程式/mission_manifest.py"),
        Path("控制介面程式/mission_resolver.py"),
        Path("控制介面程式/navigation_pose_runtime.py"),
        Path("控制介面程式/workspace_layout.py"),
    ):
        destination = package / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SCRIPT.parents[2] / relative, destination)
    (package / "定位演算法").mkdir(parents=True)
    (package / "地圖檔").mkdir(parents=True)
    display = package / "控制介面程式/operator_interface/resolve_display.sh"
    display.parent.mkdir(parents=True, exist_ok=True)
    display.write_text(
        "configure_operator_display() { export DISPLAY=:0; }\n",
        encoding="utf-8",
    )
    manifest_tool = package / "tools/package_manifest.py"
    manifest_tool.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACKAGE_MANIFEST_TOOL, manifest_tool)
    (package / "PORTABLE_PACKAGE.json").write_text(
        '{"schema":"sfm-portable-live-runtime/v1",'
        '"package_kind":"live-operator-runtime",'
        '"entrypoint":"一鍵啟動.sh"}\n',
        encoding="utf-8",
    )
    _write_fake_mission_selection(package)
    subprocess.run(
        [sys.executable, str(manifest_tool), "generate", "--root", str(package)],
        check=True,
        capture_output=True,
        text=True,
    )
    return package


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fake_mission_selection(package: Path) -> Path:
    mission_root = package / "mission fixture with spaces"
    assets = mission_root / "assets"
    components = mission_root / "components"
    receipts = mission_root / "receipts"
    for path, content in (
        (assets / "map.ply", b"map"),
        (assets / "reference_poses.json", b"poses"),
        (assets / "map_align.json", b"align"),
        (assets / "bundle.pt", b"bundle"),
        (assets / "profile.json", b"profile"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def reference(path: Path, base: Path) -> dict[str, str]:
        return {
            "path": os.path.relpath(path, base),
            "sha256": _sha256(path),
        }

    vehicle = components / "vehicle.json"
    vehicle.parent.mkdir(parents=True, exist_ok=True)
    vehicle.write_text(
        json.dumps(
            {
                "schema": "sfm-vehicle/v1",
                "vehicle_id": "fixture_aircraft",
                "revision": "r1",
                "adapter": "fixture_adapter",
                "model": "Fixture aircraft",
                "serials": [],
                "capabilities": ["rgb_720p"],
                "required_calibrations": [],
                "limits": {"max_speed_mps": 1.0},
                "camera": {
                    "camera_id": "front",
                    "pipeline_id": "camera_pipeline_v1",
                    "model": "PINHOLE",
                    "width": 1280,
                    "height": 720,
                    "params": [900.0, 900.0, 640.0, 360.0],
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    site = components / "site.json"
    site.write_text(
        json.dumps(
            {
                "schema": "sfm-site/v1",
                "site_id": "fixture_site",
                "display_name": "Fixture site",
                "site_frame_id": "fixture_site_enu",
                "units": "m",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    map_manifest = components / "map.json"
    map_manifest.write_text(
        json.dumps(
            {
                "schema": "sfm-map-revision/v1",
                "site_id": "fixture_site",
                "map_revision_id": "map_v1",
                "coordinate_frame": {
                    "id": "map_v1_frame",
                    "convention": "glomap",
                    "horizontal_axes": ["x", "z"],
                    "up_axis": "-y",
                    "handedness": "right",
                    "units": "map",
                },
                "assets": {
                    "map_ply": reference(assets / "map.ply", components),
                    "reference_poses": reference(
                        assets / "reference_poses.json", components
                    ),
                    "map_align": reference(assets / "map_align.json", components),
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    localizer = components / "localizer.json"
    localizer.write_text(
        json.dumps(
            {
                "schema": "sfm-localizer-variant/v1",
                "algorithm_id": "fixture_localizer",
                "variant_id": "variant_v1",
                "provider_api_version": 1,
                "pose_contract_version": 1,
                "map_revision_id": "map_v1",
                "coordinate_frame_id": "map_v1_frame",
                "camera_profiles": ["camera_pipeline_v1"],
                "required_vehicle_capabilities": ["rgb_720p"],
                "quality_gate_id": "quality_v1",
                "artifacts": {
                    "bundle": reference(assets / "bundle.pt", components),
                    "profile": reference(assets / "profile.json", components),
                },
                "runtime": {"device": "test"},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    quality = receipts / "quality.json"
    quality.parent.mkdir(parents=True, exist_ok=True)
    quality.write_text(
        json.dumps(
            {
                "schema": "sfm-calibration-receipt/v1",
                "receipt_id": "quality_v1",
                "kind": "localizer_quality",
                "subject": "quality_v1",
                "passed": True,
                "issued_at": "2026-08-01T00:00:00Z",
                "expires_at": None,
                "details": {},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    selection = mission_root / "selections" / "selected mission.json"
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(
        json.dumps(
            {
                "schema": "sfm-mission-selection/v1",
                "selection_id": "fixture_mission",
                "vehicle": reference(vehicle, selection.parent),
                "site": reference(site, selection.parent),
                "map": reference(map_manifest, selection.parent),
                "localizer": reference(localizer, selection.parent),
                "route": None,
                "calibrations": [reference(quality, selection.parent)],
                "approval": None,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return selection


def _fake_selection_path(package: Path) -> Path:
    return package / "mission fixture with spaces/selections/selected mission.json"


def run_portable_launcher(
    launcher: Path, *, dry_run: str, package: Path, **overrides: str
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in LAUNCH_ENV | {
        "SFM_PYTHON",
        "SFM_VENV_DIR",
        "SFM_WORKSPACE_ROOT",
        "SFM_PORTABLE_ALLOW_EXTERNAL_PYTHON",
    }:
        env.pop(name, None)
    env.update(
        {
            "SFM_LAUNCH_DRY_RUN": dry_run,
            "SFM_MAX_PERFORMANCE": "0",
            "SFM_UI_PYTHON": sys.executable,
            **overrides,
        }
    )
    if launcher.parent.name == "真機串流":
        env["SFM_MISSION_SELECTION"] = str(_fake_selection_path(package))
    else:
        env["SFM_MISSION_SELECTION"] = str(_fake_selection_path(package))
        env["SFM_SITE_PROFILE"] = str(package / "profile.json")
    return subprocess.run(
        [str(launcher)],
        cwd=launcher.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize(
    "relative_launcher",
    (
        Path("控制介面程式/operator_interface/start_anafi_live.sh"),
        Path("控制介面程式/真機串流/啟動.sh"),
    ),
)
def test_tampered_portable_manifest_fails_before_ui_startup(
    tmp_path: Path, relative_launcher: Path
) -> None:
    package = make_fake_portable_package(tmp_path)
    manifest = package / "MANIFEST.tsv"
    rows = manifest.read_text(encoding="utf-8").splitlines()
    size, _digest, relative = rows[1].split("\t", 2)
    rows[1] = f"{size}\t{'0' * 64}\t{relative}"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    call_log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    write_executable(fake_python, 'printf \'python started\\n\' >> "$CALL_LOG"\n')

    result = run_portable_launcher(
        package / relative_launcher,
        dry_run="0",
        package=package,
        CALL_LOG=str(call_log),
        SFM_UI_PYTHON=str(fake_python),
        IP="192.168.42.1",
        CTRL="drone",
    )

    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "SHA-256 mismatch" in result.stdout
    assert not call_log.exists(), "manifest verification must precede UI startup"
    assert "dry-run command" not in result.stdout


@pytest.mark.parametrize(
    "relative_launcher",
    (
        Path("控制介面程式/operator_interface/start_anafi_live.sh"),
        Path("控制介面程式/真機串流/啟動.sh"),
    ),
)
def test_valid_portable_manifest_reaches_dry_run_without_connecting(
    tmp_path: Path, relative_launcher: Path
) -> None:
    package = make_fake_portable_package(tmp_path)
    result = run_portable_launcher(
        package / relative_launcher,
        dry_run="1",
        package=package,
    )

    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "portable package manifest OK" in result.stdout
    assert "dry-run command" in result.stdout


@pytest.mark.parametrize(
    "relative_launcher",
    (
        Path("控制介面程式/operator_interface/start_anafi_live.sh"),
        Path("控制介面程式/真機串流/啟動.sh"),
    ),
)
def test_non_git_runtime_rejects_missing_portable_metadata(
    tmp_path: Path, relative_launcher: Path
) -> None:
    package = make_fake_portable_package(tmp_path)
    (package / "PORTABLE_PACKAGE.json").unlink()

    result = run_portable_launcher(
        package / relative_launcher,
        dry_run="1",
        package=package,
    )

    assert result.returncode == 2
    assert "missing PORTABLE_PACKAGE.json" in result.stderr
    assert "dry-run command" not in result.stdout


@pytest.mark.parametrize(
    "relative_launcher",
    (
        Path("控制介面程式/operator_interface/start_anafi_live.sh"),
        Path("控制介面程式/真機串流/啟動.sh"),
    ),
)
def test_portable_launcher_rejects_unbound_package_local_venv(
    tmp_path: Path, relative_launcher: Path
) -> None:
    package = make_fake_portable_package(tmp_path)
    fake_python = package / ".venv/bin/python"
    fake_python.parent.mkdir(parents=True)
    write_executable(fake_python, "exit 99\n")

    result = run_portable_launcher(
        package / relative_launcher,
        dry_run="1",
        package=package,
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 2
    assert "not bound to this portable manifest" in result.stderr
    assert "dry-run command" not in result.stdout


def test_direct_ip_derives_drone_and_preserves_benchmark_flags():
    result = run_launcher(
        IP="192.168.42.1",
        LOC_BENCH_TRACK="1",
        LOC_EVERY_N="2",
    )

    assert result.returncode == 0, result.stderr
    assert "--ip 192.168.42.1 --controller drone" in result.stdout
    assert "--max-altitude-m 50 --max-distance-m 100" in result.stdout
    assert "--auto-inspect --boot-lock-ms 0" in result.stdout
    assert "--loc-force-track-bench" in result.stdout
    assert "--loc-every-n-frames 2" in result.stdout


def test_skycontroller_derives_field_ip_without_network_probe():
    result = run_launcher(CTRL="skycontroller3")

    assert result.returncode == 0, result.stderr
    assert "--ip 192.168.53.1 --controller skycontroller3" in result.stdout


def test_firmware_limit_defaults_can_be_overridden_from_environment():
    result = run_launcher(SFM_MAX_ALTITUDE_M="18", SFM_MAX_DISTANCE_M="75")

    assert result.returncode == 0, result.stderr
    assert "--max-altitude-m 18 --max-distance-m 75" in result.stdout


def test_launcher_leaves_the_distance_geofence_to_the_documented_env_switch():
    """The launcher must NOT pin the flag.

    It used to always pass "${SFM_DISTANCE_GEOFENCE_FLAG:---no-distance-geofence}",
    and an explicit CLI flag beats the env-derived argparse default -- so
    SFM_DISTANCE_GEOFENCE, the switch flight_operator_app's --help advertises,
    could never take effect through the supported launch path. The OFF default is
    unchanged: it now comes from env_bool("SFM_DISTANCE_GEOFENCE", False).
    """
    off = run_launcher()
    assert off.returncode == 0, off.stderr
    # "distance-geofence", not "--distance-geofence": the latter does not appear
    # inside "--no-distance-geofence", so it would pass against the very defect
    # this guards -- the launcher pinning the flag off.
    assert "distance-geofence" not in off.stdout

    on = run_launcher(SFM_DISTANCE_GEOFENCE="1")
    assert on.returncode == 0, on.stderr
    # Still not pinned on the command line; the app reads the variable itself,
    # which it inherits from this environment.
    assert "distance-geofence" not in on.stdout.replace("SFM_DISTANCE_GEOFENCE=1", "")
    assert "SFM_DISTANCE_GEOFENCE=1" in on.stdout


@pytest.mark.parametrize(
    ("ip", "controller"),
    (
        ("192.168.42.1", "skycontroller3"),
        ("192.168.53.1", "drone"),
        ("192.168.53.1", "anafi"),
    ),
)
def test_inconsistent_ip_controller_pair_fails_before_launch(ip, controller):
    result = run_launcher(IP=ip, CTRL=controller)

    assert result.returncode == 2
    assert "inconsistent IP/controller pair" in result.stderr
    assert "dry-run command" not in result.stdout


def test_max_performance_defaults_to_gamemode_prefix_in_dry_run(tmp_path: Path):
    gamemoderun = tmp_path / "gamemoderun"
    write_executable(gamemoderun, 'exec "$@"\n')

    result = run_launcher(PATH=f"{tmp_path}:{os.environ['PATH']}")

    assert result.returncode == 0, result.stderr
    assert f"{gamemoderun} {sys.executable}" in result.stdout
    assert "sustained CPU thread budget: 4" in result.stdout


def test_max_performance_zero_skips_gamemode_prefix_in_dry_run(tmp_path: Path):
    gamemoderun = tmp_path / "gamemoderun"
    write_executable(gamemoderun, 'exec "$@"\n')

    result = run_launcher(
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        SFM_MAX_PERFORMANCE="0",
    )

    assert result.returncode == 0, result.stderr
    assert str(gamemoderun) not in result.stdout
    assert f"dry-run command: {sys.executable}" in result.stdout


def test_invalid_max_performance_value_fails_before_launch():
    result = run_launcher(SFM_MAX_PERFORMANCE="yes")

    assert result.returncode == 2
    assert "SFM_MAX_PERFORMANCE must be 0 or 1" in result.stderr
    assert "dry-run command" not in result.stdout


def test_invalid_cpu_thread_budget_fails_before_launch():
    result = run_launcher(SFM_CPU_THREADS="0")

    assert result.returncode == 2
    assert "SFM_CPU_THREADS must be a positive integer" in result.stderr
    assert "dry-run command" not in result.stdout


def test_live_launcher_rejects_system_site_packages_venv(tmp_path: Path):
    venv_dir = tmp_path / "venv"
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python"
    write_executable(fake_python, "exit 0\n")
    (venv_dir / "pyvenv.cfg").write_text(
        "include-system-site-packages = true\n"
    )

    result = run_launcher(
        SFM_LAUNCH_DRY_RUN="0",
        SFM_MAX_PERFORMANCE="0",
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 2
    assert "include-system-site-packages=true" in result.stderr


def test_live_max_performance_is_best_effort_and_wraps_app(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    write_executable(
        fake_python,
        'printf \'threads %s/%s/%s/%s\\n\' "$OPENCV_FOR_THREADS_NUM" '
        '"$OMP_NUM_THREADS" "$MKL_NUM_THREADS" "$OPENBLAS_NUM_THREADS" '
        '>> "$CALL_LOG"\nprintf \'python %s\\n\' "$*" >> "$CALL_LOG"\n',
    )
    write_executable(
        bin_dir / "powerprofilesctl",
        'printf \'powerprofilesctl %s\\n\' "$*" >> "$CALL_LOG"\n'
        'if [[ "$1" == "get" ]]; then echo balanced; exit 0; fi\nexit 1\n',
    )
    write_executable(
        bin_dir / "gsettings",
        'printf \'gsettings %s\\n\' "$*" >> "$CALL_LOG"\n'
        'if [[ "$1" == "get" ]]; then echo true; exit 0; fi\nexit 1\n',
    )
    write_executable(
        bin_dir / "gamemoderun",
        'printf \'gamemoderun\\n\' >> "$CALL_LOG"\nexec "$@"\n',
    )

    result = run_launcher(
        CALL_LOG=str(call_log),
        CTRL="drone",
        IP="192.168.42.1",
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SFM_LAUNCH_DRY_RUN="0",
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 0, result.stderr
    calls = call_log.read_text().splitlines()
    assert "powerprofilesctl set performance" in calls
    assert (
        "gsettings set org.gnome.settings-daemon.plugins.power "
        "power-saver-profile-on-low-battery false"
    ) in calls
    assert "gamemoderun" in calls
    assert "threads 4/4/4/4" in calls
    assert any(
        line.startswith(
            f"python -u {APP} --interface real-flight"
        )
        for line in calls
    )
    assert "continuing without it" in result.stderr


@pytest.mark.parametrize("dry_run", ["0", "1"])
@pytest.mark.parametrize(
    ("overrides", "ip", "controller"),
    (
        ({}, "192.168.53.1", "skycontroller3"),
        ({"IP": "192.168.53.1"}, "192.168.53.1", "skycontroller3"),
        ({"CTRL": "skycontroller3"}, "192.168.53.1", "skycontroller3"),
        ({"IP": "192.168.42.1"}, "192.168.42.1", "drone"),
        ({"CTRL": "drone"}, "192.168.42.1", "drone"),
        (
            {"IP": "10.0.0.2", "CTRL": "skycontroller3"},
            "10.0.0.2", "skycontroller3",
        ),
    ),
)
def test_offline_launcher_uses_selected_target_without_network_probes(
    tmp_path: Path, dry_run: str, overrides: dict[str, str], ip: str, controller: str
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.log"
    call_log.touch()
    fake_python = tmp_path / "python"
    write_executable(fake_python, 'printf \'%s\\n\' "$*" >> "$CALL_LOG"\n')
    for name in ("ping", "curl"):
        write_executable(
            bin_dir / name,
            f'printf \'{name}\\n\' >> "$CALL_LOG"\nexit 1\n',
        )

    result = run_launcher(
        CALL_LOG=str(call_log),
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SFM_LAUNCH_DRY_RUN=dry_run,
        SFM_MAX_PERFORMANCE="0",
        SFM_UI_PYTHON=str(fake_python),
        **overrides,
    )

    assert result.returncode == 0, result.stderr
    if dry_run == "1":
        assert call_log.read_text() == ""
        command = shlex.split(result.stdout.split("[start] dry-run command:", 1)[1])
        assert command[0] == str(fake_python)
        command = command[1:]
    else:
        calls = call_log.read_text().splitlines()
        assert len(calls) == 1
        command = shlex.split(calls[0])
    assert command[:8] == [
        "-u", str(APP), "--interface", "real-flight",
        "--ip", ip, "--controller", controller,
    ]


def test_live_max_performance_restores_session_settings_and_exit_code(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.log"
    power_state = tmp_path / "power.state"
    battery_state = tmp_path / "battery.state"
    fake_python = tmp_path / "python"
    write_executable(
        fake_python,
        'printf \'python sees %s/%s\\n\' "$(< "$POWER_STATE")" '
        '"$(< "$BATTERY_STATE")" >> "$CALL_LOG"\nexit 7\n',
    )
    write_executable(
        bin_dir / "powerprofilesctl",
        'if [[ "$1" == "get" ]]; then\n'
        '  [[ -f "$POWER_STATE" ]] && cat "$POWER_STATE" || echo balanced\n'
        'else\n'
        '  printf \'power set %s\\n\' "$2" >> "$CALL_LOG"\n'
        '  printf \'%s\\n\' "$2" > "$POWER_STATE"\n'
        'fi\n',
    )
    write_executable(
        bin_dir / "gsettings",
        'if [[ "$1" == "get" ]]; then\n'
        '  [[ -f "$BATTERY_STATE" ]] && cat "$BATTERY_STATE" || echo true\n'
        'else\n'
        '  printf \'battery set %s\\n\' "$4" >> "$CALL_LOG"\n'
        '  printf \'%s\\n\' "$4" > "$BATTERY_STATE"\n'
        'fi\n',
    )
    write_executable(bin_dir / "gamemoderun", 'exec "$@"\n')

    result = run_launcher(
        BATTERY_STATE=str(battery_state),
        CALL_LOG=str(call_log),
        CTRL="drone",
        IP="192.168.42.1",
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        POWER_STATE=str(power_state),
        SFM_LAUNCH_DRY_RUN="0",
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 7
    assert call_log.read_text().splitlines() == [
        "power set performance",
        "battery set false",
        "python sees performance/false",
        "battery set true",
        "power set balanced",
    ]
    assert power_state.read_text().strip() == "balanced"
    assert battery_state.read_text().strip() == "true"


@pytest.mark.parametrize(
    ("signal_number", "signal_label", "expected_returncode"),
    (
        (signal.SIGTERM, "term", 143),
        (signal.SIGHUP, "hup", 129),
    ),
)
def test_live_max_performance_forwards_signal_before_restoring(
    tmp_path: Path,
    signal_number: signal.Signals,
    signal_label: str,
    expected_returncode: int,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.log"
    ready = tmp_path / "ready"
    power_state = tmp_path / "power.state"
    battery_state = tmp_path / "battery.state"
    fake_python = tmp_path / "python"
    write_executable(
        fake_python,
        'trap \'printf "python term\\n" >> "$CALL_LOG"; exit 143\' TERM\n'
        'trap \'printf "python hup\\n" >> "$CALL_LOG"; exit 129\' HUP\n'
        'touch "$READY"\nwhile true; do sleep 0.05; done\n',
    )
    write_executable(
        bin_dir / "powerprofilesctl",
        'if [[ "$1" == "get" ]]; then\n'
        '  [[ -f "$POWER_STATE" ]] && cat "$POWER_STATE" || echo balanced\n'
        'else\n'
        '  printf \'power set %s\\n\' "$2" >> "$CALL_LOG"\n'
        '  printf \'%s\\n\' "$2" > "$POWER_STATE"\n'
        'fi\n',
    )
    write_executable(
        bin_dir / "gsettings",
        'if [[ "$1" == "get" ]]; then\n'
        '  [[ -f "$BATTERY_STATE" ]] && cat "$BATTERY_STATE" || echo true\n'
        'else\n'
        '  printf \'battery set %s\\n\' "$4" >> "$CALL_LOG"\n'
        '  printf \'%s\\n\' "$4" > "$BATTERY_STATE"\n'
        'fi\n',
    )
    write_executable(bin_dir / "gamemoderun", 'exec "$@"\n')
    env = os.environ.copy()
    for name in LAUNCH_ENV:
        env.pop(name, None)
    env.update({
        "BATTERY_STATE": str(battery_state),
        "CALL_LOG": str(call_log),
        "CTRL": "drone",
        "DISPLAY": HEADLESS_DISPLAY,
        "IP": "192.168.42.1",
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "POWER_STATE": str(power_state),
        "READY": str(ready),
        "SFM_MISSION_SELECTION": "offline-shell-fixture",
        "SFM_LAUNCH_DRY_RUN": "0",
        "SFM_UI_PYTHON": str(fake_python),
    })
    process = subprocess.Popen(
        [str(SCRIPT)],
        cwd=SCRIPT.parent,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if ready.exists():
                break
            time.sleep(0.01)
        assert ready.exists(), "fake UI did not start"
        os.kill(process.pid, signal_number)
        stdout, stderr = process.communicate(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    assert process.returncode == expected_returncode, (stdout, stderr)
    calls = call_log.read_text().splitlines()
    assert calls == [
        "power set performance",
        "battery set false",
        f"python {signal_label}",
        "battery set true",
        "power set balanced",
    ]


def test_live_max_performance_zero_skips_all_tuning(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    write_executable(fake_python, 'printf \'python %s\\n\' "$*" >> "$CALL_LOG"\n')
    for name in ("powerprofilesctl", "gsettings", "gamemoderun"):
        write_executable(
            bin_dir / name,
            f'printf \'{name}\\n\' >> "$CALL_LOG"\nexit 1\n',
        )

    result = run_launcher(
        CALL_LOG=str(call_log),
        CTRL="drone",
        IP="192.168.42.1",
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SFM_LAUNCH_DRY_RUN="0",
        SFM_MAX_PERFORMANCE="0",
        SFM_UI_PYTHON=str(fake_python),
    )

    assert result.returncode == 0, result.stderr
    calls = call_log.read_text().splitlines()
    assert len(calls) == 1
    assert calls[0].startswith("python ")


@pytest.mark.parametrize(
    "args",
    (
        ("--video", "/tmp/replay.mp4"),
        ("--video=/tmp/replay.mp4",),
        ("--interface", "simulated-stream"),
        ("--interface=simulated-stream",),
    ),
)
def test_real_launcher_rejects_cross_interface_arguments(args: tuple[str, ...]):
    result = run_launcher(*args)

    assert result.returncode == 2
    assert "rejects cross-interface argument" in result.stderr
    assert "dry-run command" not in result.stdout


@pytest.mark.parametrize("selection", ["", "   "])
def test_missing_selection_fails_before_ui_startup(tmp_path: Path, selection):
    call_log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    write_executable(fake_python, 'printf \'python started\\n\' >> "$CALL_LOG"\n')
    result = run_launcher(
        CALL_LOG=str(call_log),
        SFM_MISSION_SELECTION=selection,
        SFM_LAUNCH_DRY_RUN="0",
        SFM_UI_PYTHON=str(fake_python),
    )
    assert result.returncode == 2
    assert "requires SFM_MISSION_SELECTION" in result.stderr
    assert not call_log.exists()
