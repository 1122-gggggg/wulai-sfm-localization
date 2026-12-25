"""Unit, closed-loop, CLI, safety, and UI tests for ANAFI GPS navigation integration."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OPERATOR_DIR = ROOT / "控制介面程式" / "operator_interface"
for path in (
    OPERATOR_DIR,
    OPERATOR_DIR.parent,
    ROOT / "定位演算法" / "flight_control",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ardupilot_nav import (  # noqa: E402
    HermiteSpline3D,
    MissionCommand,
    MissionPlan,
    NavParams,
    SCurveProfile,
    WaypointItem,
    WaypointNavigator,
    YawBehavior,
    calc_corner_speed,
    calc_leash_length,
    generate_survey_grid,
    sqrt_controller,
)
from backend_contract import ControlAction, ControlRequest, ControlResult  # noqa: E402
import flight_operator_app as app_module  # noqa: E402
from gps_mission import (  # noqa: E402
    GPS_AUTHORITY_MAX_PCT,
    GPS_AUTHORITY_MIN_PCT,
    LiveGpsMission,
    SimulatedGpsPlant,
)
from gps_telemetry import (  # noqa: E402
    GpsFix,
    GpsTrackRecorder,
    bearing_rad,
    haversine_distance_m,
    llh_to_ned,
    ned_to_body_horizontal,
    ned_to_llh,
    read_gps_fix,
    wrap_pi,
)
from operator_gps_controller import OperatorGpsController  # noqa: E402
from satellite_tiles import (  # noqa: E402
    PROVIDER_OPTIONS,
    TILE_SIZE,
    SatelliteTileManager,
    lat_lon_to_tile_xy,
    lat_lon_to_world_px,
    meters_per_pixel,
    world_px_to_lat_lon,
)
from simulated_backend import DroneBackend  # noqa: E402


def _display_available() -> bool:
    try:
        import tkinter as tk

        root = tk.Tk()
    except Exception:
        return False
    root.destroy()
    return True


def _destroy_operator(operator: app_module.OperatorApp) -> None:
    operator._gps_ctrl().close()
    depth_inspector = operator.__dict__.get("_depth_inspector")
    if depth_inspector is not None:
        depth_inspector.close()
    operator.destroy()


class _FakeGpsLiveAnafi:
    is_live = True
    with_video = True
    nudge_pct = 10
    connection_target = "192.168.53.1"

    def __init__(self, *, pilot_sticks: bool = False) -> None:
        from operator_state import ANAFI

        self.aircraft_profile = ANAFI
        self._connection_ready = True
        self._inventory_takeoff_ready = True
        self._shutdown_latched = False
        self._pulse_token = 1
        self._nudge_held: set[str] = set()
        self.runtime_safety_latched = False
        self.maneuver_in_progress = None
        self.pilot_sticks = pilot_sticks
        self.stick_deflected = False
        self._home_latitude_deg = 22.627300
        self._home_longitude_deg = 120.301400
        self._home_altitude_m = 2.0
        self.sent: list[tuple[tuple[float, float, float, float], int, str]] = []
        self.clears = 0
        self.commands: list[ControlRequest] = []
        self._cleanup_done = False
        now_ns = time.monotonic_ns()
        self.state = SimpleNamespace(
            control_owner="SKYCONTROLLER" if pilot_sticks else "PC",
            link_ok=True,
            flight_state="hovering",
            battery_pct=88.0,
            battery_mono_ns=now_ns,
            telemetry_read_mono_ns=now_ns,
            ground_speed_mono_ns=now_ns,
            ground_speed_mps=0.0,
            gimbal_pitch_deg=-90.0,
            zoom=1.0,
            autonomous_speed_limit_enabled=True,
            autonomous_speed_limit_mps=1.5,
            max_altitude_m=50.0,
            max_distance_m=100.0,
            distance_geofence_enabled=True,
            gps_fixed=True,
            gps_satellites=12,
            gps_latitude_deg=22.627300,
            gps_longitude_deg=120.301400,
            gps_altitude_m=12.0,
            gps_latitude_accuracy_m=1.1,
            gps_longitude_accuracy_m=1.1,
            gps_altitude_accuracy_m=1.5,
            gps_read_mono_ns=now_ns,
            drone_altitude_m=10.0,
            altitude_m=10.0,
            altitude_mono_ns=now_ns,
            agl_altitude_m=10.0,
            pose=np.zeros(4, dtype=float),
            att_roll=0.0,
            att_pitch=0.0,
            att_yaw=0.0,
            speed_north_mps=0.0,
            speed_east_mps=0.0,
            speed_down_mps=0.0,
            drone_magnetometer_required=0,
            drone_magnetometer_started=False,
            drone_magnetometer_failed=False,
            drone_magnetometer_x_done=True,
            drone_magnetometer_y_done=True,
            drone_magnetometer_z_done=True,
            home_valid=True,
        )

    def via_skycontroller(self) -> bool:
        return True

    def _stick_monitor_ready(self) -> bool:
        return True

    def pilot_override_active(self) -> bool:
        return self.pilot_sticks

    def _magnetometer_control_error(self) -> str | None:
        return None

    def set_nudge_vector(
        self,
        roll: float,
        pitch: float,
        yaw: float,
        gaz: float,
        *,
        authority_pct: int | None = None,
        auto_run_id: str | None = None,
    ) -> bool:
        if self.pilot_sticks:
            return False
        self.sent.append(((roll, pitch, yaw, gaz), int(authority_pct or 0), auto_run_id or ""))
        return True

    def clear_nudge_vector(self) -> None:
        self.clears += 1

    def poll(self):
        now_ns = time.monotonic_ns()
        self.state.telemetry_read_mono_ns = now_ns
        self.state.gps_read_mono_ns = now_ns
        self.state.altitude_mono_ns = now_ns
        return self.state

    def command(self, name_or_req, **payload):
        if isinstance(name_or_req, ControlRequest):
            self.commands.append(name_or_req)
            if name_or_req.action is ControlAction.PC_CONTROL:
                self.pilot_sticks = False
                self.state.control_owner = "PC"
                return ControlResult.completed(self.state, raw_result=True)
            if name_or_req.action is ControlAction.MANUAL:
                self.pilot_sticks = True
                self.state.control_owner = "SKYCONTROLLER"
                return ControlResult.completed(self.state, raw_result=True)
            return ControlResult.completed(self.state, raw_result=True)
        return True


class GeodesyAndTelemetryTest(unittest.TestCase):
    def test_llh_ned_round_trip_and_bearing(self) -> None:
        origin = (22.627300, 120.301400, 2.0)
        for north, east, down in ((150.0, -80.0, -15.0), (-240.0, 310.0, -25.0), (0.0, 0.0, 0.0)):
            lat, lon, alt = ned_to_llh(*origin, north, east, down)
            n2, e2, d2 = llh_to_ned(*origin, lat, lon, alt)
            self.assertAlmostEqual(n2, north, delta=1e-3)
            self.assertAlmostEqual(e2, east, delta=1e-3)
            self.assertAlmostEqual(d2, down, delta=1e-6)

        lat_n, lon_n, _ = ned_to_llh(*origin, 100.0, 0.0, 0.0)
        self.assertAlmostEqual(
            haversine_distance_m(origin[0], origin[1], lat_n, lon_n), 100.0, delta=0.5
        )
        self.assertAlmostEqual(
            math.degrees(bearing_rad(origin[0], origin[1], lat_n, lon_n)), 0.0, delta=0.2
        )

        lat_e, lon_e, _ = ned_to_llh(*origin, 0.0, 100.0, 0.0)
        self.assertAlmostEqual(
            math.degrees(bearing_rad(origin[0], origin[1], lat_e, lon_e)), 90.0, delta=0.2
        )

    def test_ned_to_body_horizontal_four_cardinals(self) -> None:
        r, f = ned_to_body_horizontal(2.0, 1.0, 0.0)
        self.assertAlmostEqual(f, 2.0, delta=1e-9)
        self.assertAlmostEqual(r, 1.0, delta=1e-9)
        r, f = ned_to_body_horizontal(2.0, 1.0, math.pi * 0.5)
        self.assertAlmostEqual(f, 1.0, delta=1e-9)
        self.assertAlmostEqual(r, -2.0, delta=1e-9)
        r, f = ned_to_body_horizontal(2.0, 1.0, math.pi)
        self.assertAlmostEqual(f, -2.0, delta=1e-9)
        self.assertAlmostEqual(r, -1.0, delta=1e-9)
        r, f = ned_to_body_horizontal(2.0, 1.0, -math.pi * 0.5)
        self.assertAlmostEqual(f, -1.0, delta=1e-9)
        self.assertAlmostEqual(r, 2.0, delta=1e-9)

    def test_read_gps_fix_rejects_anafi_sentinel_and_zero_pair(self) -> None:
        now_ns = time.monotonic_ns()
        st = SimpleNamespace(
            gps_fixed=True,
            gps_latitude_deg=500.0,
            gps_longitude_deg=500.0,
            gps_altitude_m=500.0,
            gps_satellites=0,
            gps_read_mono_ns=now_ns,
        )
        fix = read_gps_fix(st, now_ns * 1e-9)
        self.assertFalse(fix.valid_coordinates)
        self.assertFalse(fix.has_fix)

        st.gps_latitude_deg = 0.0
        st.gps_longitude_deg = 0.0
        self.assertFalse(read_gps_fix(st, now_ns * 1e-9).valid_coordinates)

        st.gps_latitude_deg = 22.6273
        st.gps_longitude_deg = 120.3014
        st.gps_altitude_m = 14.5
        fix_ok = read_gps_fix(st, now_ns * 1e-9)
        self.assertTrue(fix_ok.has_fix)
        self.assertAlmostEqual(fix_ok.altitude_amsl_m or 0.0, 14.5)

    def test_track_recorder_writes_csv_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "track.csv"
            jsonl_p = Path(tmp) / "track.jsonl"
            rec = GpsTrackRecorder()
            rec.start(csv_path=csv_p, jsonl_path=jsonl_p)
            rec.record(GpsFix(latitude_deg=22.6273, longitude_deg=120.3014, fixed=True, satellites=11))
            rec.record(GpsFix(latitude_deg=22.6274, longitude_deg=120.3015, fixed=True, satellites=12))
            rec.stop()
            self.assertEqual(rec.count, 2)
            with csv_p.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["satellites"], "11")
            jrows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(jrows), 2)


class ArduPilotMathAndSCurveTest(unittest.TestCase):
    def test_sqrt_controller_linear_sqrt_symmetry_and_dt_clamp(self) -> None:
        self.assertAlmostEqual(sqrt_controller(0.5, 1.0, 1.0), 0.5)
        self.assertAlmostEqual(sqrt_controller(-0.5, 1.0, 1.0), -0.5)
        self.assertAlmostEqual(sqrt_controller(2.5, 1.0, 1.0), 2.0)
        self.assertAlmostEqual(sqrt_controller(-2.5, 1.0, 1.0), -2.0)
        self.assertAlmostEqual(sqrt_controller(0.1, 10.0, 5.0, dt=0.2), 0.5)

    def test_scurve_respects_kinematic_limits_and_reaches_goal_without_overshoot(self) -> None:
        sc = SCurveProfile(40.0, v_start=0.0, v_max=2.5, v_end=0.0, a_max=1.0, j_max=2.0)
        prev_a = 0.0
        dt = 0.05
        max_v = 0.0
        max_a = 0.0
        max_j = 0.0
        for _ in range(800):
            s, v, a = sc.advance(dt)
            max_v = max(max_v, v)
            max_a = max(max_a, abs(a))
            if not sc.finished:
                max_j = max(max_j, abs(a - prev_a) / dt)
            prev_a = a
            self.assertLessEqual(s, 40.0 + 1e-6)
            if sc.finished:
                break
        self.assertTrue(sc.finished)
        self.assertAlmostEqual(sc.s, 40.0, delta=1e-4)
        self.assertLessEqual(max_v, 2.5 + 1e-6)
        self.assertLessEqual(max_a, 1.0 + 1e-6)
        self.assertLessEqual(max_j, 2.0 + 0.05)

    def test_corner_speed_and_hermite_spline(self) -> None:
        v_straight = calc_corner_speed(3.0, 1.0, 2.0, (1.0, 0.0), (1.0, 0.0))
        v_gentle = calc_corner_speed(3.0, 1.0, 2.0, (1.0, 0.0), (1.0, 0.5))
        v_sharp = calc_corner_speed(3.0, 1.0, 2.0, (1.0, 0.0), (0.0, 1.0))
        self.assertAlmostEqual(v_straight, 3.0)
        self.assertGreater(v_gentle, v_sharp)
        self.assertEqual(v_sharp, 0.0)

        spline = HermiteSpline3D((0.0, 0.0, -10.0), (20.0, 20.0, -12.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.assertGreater(spline.length, 28.0)
        p0, _ = spline.evaluate(0.0)
        p1, _ = spline.evaluate(spline.length)
        self.assertAlmostEqual(p0[0], 0.0, delta=1e-3)
        self.assertAlmostEqual(p1[0], 20.0, delta=1e-3)
        self.assertAlmostEqual(p1[1], 20.0, delta=1e-3)
        self.assertGreater(calc_leash_length(2.0, 1.0, 0.8), 1.0)


class MissionPlanningAndClosedLoopTest(unittest.TestCase):
    def test_qgc_wpl_and_json_round_trip_and_survey_grid(self) -> None:
        origin = (22.627300, 120.301400)
        plan = generate_survey_grid(
            origin[0],
            origin[1],
            width_m=30.0,
            length_m=40.0,
            lane_spacing_m=15.0,
            altitude_m=15.0,
            heading_deg=30.0,
            spline_turns=True,
            add_rtl=True,
        )
        self.assertGreaterEqual(len(plan.items), 5)
        self.assertEqual(plan.items[-1].command, MissionCommand.RTL)

        parsed_wpl = MissionPlan.from_qgc_wpl(plan.to_qgc_wpl(origin[0], origin[1], 2.0))
        self.assertEqual(len(parsed_wpl.items), len(plan.items))
        self.assertEqual(parsed_wpl.items[0].command, MissionCommand.SPLINE_WAYPOINT)

        parsed_json = MissionPlan.from_json_dict(plan.to_json_dict())
        self.assertEqual(len(parsed_json.items), len(plan.items))

    def test_geofence_validation_radius_alt_and_polygon(self) -> None:
        params = NavParams(fence_radius_m=50.0, fence_alt_max_m=30.0, fence_alt_min_m=2.0)
        home = (22.627300, 120.301400)
        far_lat, far_lon, _ = ned_to_llh(home[0], home[1], 0.0, 75.0, 0.0, 0.0)
        plan = MissionPlan(
            items=[WaypointItem(MissionCommand.WAYPOINT, far_lat, far_lon, 40.0)],
            exclusion_polygons=[
                [
                    (far_lat - 0.0001, far_lon - 0.0001),
                    (far_lat + 0.0001, far_lon - 0.0001),
                    (far_lat + 0.0001, far_lon + 0.0001),
                    (far_lat - 0.0001, far_lon + 0.0001),
                ]
            ],
        )
        errs = plan.validate(home[0], home[1], params)
        self.assertTrue(any("高度" in e for e in errs))
        self.assertTrue(any("半徑圍欄" in e for e in errs))
        self.assertTrue(any("禁飛區" in e for e in errs))

    def test_closed_loop_multi_waypoint_spline_loiter_speed_rtl_under_wind(self) -> None:
        backend = DroneBackend()
        home_lat, home_lon, home_alt = 22.627300, 120.301400, 2.0
        plant = SimulatedGpsPlant(
            backend,
            home_lat=home_lat,
            home_lon=home_lon,
            home_alt_amsl_m=home_alt,
            initial_alt_m=10.0,
            wind_ne_mps=(0.3, -0.2),
        )
        wp1 = ned_to_llh(home_lat, home_lon, home_alt, 22.0, 0.0, -12.0)
        wp2 = ned_to_llh(home_lat, home_lon, home_alt, 22.0, 22.0, -12.0)
        wp3 = ned_to_llh(home_lat, home_lon, home_alt, 0.0, 22.0, -14.0)
        plan = MissionPlan(
            items=[
                WaypointItem(MissionCommand.WAYPOINT, wp1[0], wp1[1], 12.0),
                WaypointItem(MissionCommand.DO_CHANGE_SPEED, 0.0, 0.0, 0.0, speed_mps=2.5),
                WaypointItem(MissionCommand.SPLINE_WAYPOINT, wp2[0], wp2[1], 12.0),
                WaypointItem(MissionCommand.LOITER_TIME, wp3[0], wp3[1], 14.0, hold_time_s=1.0),
                WaypointItem(MissionCommand.RTL, home_lat, home_lon, 15.0),
            ]
        )
        params = NavParams(wpnav_speed_mps=2.0, wpnav_radius_m=2.0, rtl_alt_m=15.0)
        nav = WaypointNavigator(plan, home_lat, home_lon, home_alt, params)
        nav.start(read_gps_fix(backend.state, time.monotonic()))

        phases_seen: set[str] = set()
        now = time.monotonic()
        for _ in range(1800):
            now += 0.05
            out = nav.step(read_gps_fix(backend.state, now), 0.05)
            phases_seen.add(out.phase)
            if out.phase == "completed":
                break
            plant.step((out.roll, out.pitch, out.yaw, out.gaz), 0.05, params)

        self.assertEqual(nav.phase, "completed")
        self.assertIn("holding", phases_seen)
        self.assertIn("rtl_climb", phases_seen)
        self.assertIn("rtl_return", phases_seen)
        self.assertLess(math.hypot(plant.pos_ned[0], plant.pos_ned[1]), 2.2)
        self.assertAlmostEqual(-plant.pos_ned[2], 15.0, delta=1.1)

    def test_yaw_behavior_modes_and_leash_protection(self) -> None:
        home_lat, home_lon, home_alt = 22.627300, 120.301400, 2.0
        east_wp = ned_to_llh(home_lat, home_lon, home_alt, 0.0, 30.0, -10.0)
        for behavior, expected_yaw in (
            (YawBehavior.NEVER_CHANGE, 0.0),
            (YawBehavior.FACE_NEXT_WP, math.pi * 0.5),
            (YawBehavior.FACE_ALONG_GPS_COURSE, math.pi * 0.5),
        ):
            params = NavParams(wp_yaw_behavior=behavior)
            plan = MissionPlan(
                items=[WaypointItem(MissionCommand.WAYPOINT, east_wp[0], east_wp[1], 10.0)]
            )
            nav = WaypointNavigator(plan, home_lat, home_lon, home_alt, params)
            fix = GpsFix(
                latitude_deg=home_lat,
                longitude_deg=home_lon,
                rel_altitude_m=10.0,
                fixed=True,
                yaw_rad=0.0,
                vel_n_mps=0.0,
                vel_e_mps=1.5,
            )
            nav.start(fix)
            out = nav.step(fix, 0.05)
            self.assertAlmostEqual(wrap_pi(out.desired_yaw_rad - expected_yaw), 0.0, delta=0.1)

        params = NavParams(wpnav_speed_mps=3.0, wpnav_accel_mps2=1.0, pos_xy_p=0.8)
        far_wp = ned_to_llh(home_lat, home_lon, home_alt, 60.0, 0.0, -10.0)
        nav = WaypointNavigator(
            MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, far_wp[0], far_wp[1], 10.0)]),
            home_lat,
            home_lon,
            home_alt,
            params,
        )
        frozen_fix = GpsFix(
            latitude_deg=home_lat, longitude_deg=home_lon, rel_altitude_m=10.0, fixed=True
        )
        nav.start(frozen_fix)
        for _ in range(200):
            out = nav.step(frozen_fix, 0.05)
        leash = calc_leash_length(3.0, 1.0, 0.8)
        self.assertLessEqual(math.hypot(out.target_ned[0], out.target_ned[1]), leash + 1.0)


class LiveGpsSafetyBridgeTest(unittest.TestCase):
    def test_refuses_no_fix_low_sats_stale_geofence_and_sticks(self) -> None:
        anafi = _FakeGpsLiveAnafi()
        mission = LiveGpsMission(anafi)
        wp = ned_to_llh(22.627300, 120.301400, 2.0, 20.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        params = NavParams(min_satellites=6, fence_radius_m=80.0)
        now = time.monotonic()

        anafi.state.gps_fixed = False
        self.assertFalse(mission.start(plan, params, now))
        self.assertIn("GPS", mission.reason)

        anafi.state.gps_fixed = True
        anafi.state.gps_satellites = 3
        self.assertFalse(mission.start(plan, params, now))
        self.assertIn("衛星", mission.reason)

        anafi.state.gps_satellites = 12
        anafi.state.telemetry_read_mono_ns = int((now - 5.0) * 1e9)
        self.assertFalse(mission.start(plan, params, now))
        self.assertIn("過期", mission.reason)

        anafi.state.telemetry_read_mono_ns = int(now * 1e9)
        anafi.stick_deflected = True
        self.assertFalse(mission.start(plan, params, now))
        self.assertIn("搖桿", mission.reason)

    def test_aborts_on_stick_override_gps_glitch_and_geofence_breach(self) -> None:
        anafi = _FakeGpsLiveAnafi()
        mission = LiveGpsMission(anafi)
        mission.authority_pct = 99
        self.assertEqual(mission.authority_pct, GPS_AUTHORITY_MAX_PCT)
        mission.authority_pct = 1
        self.assertEqual(mission.authority_pct, GPS_AUTHORITY_MIN_PCT)

        wp = ned_to_llh(22.627300, 120.301400, 2.0, 30.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        params = NavParams(fence_radius_m=80.0)
        now = time.monotonic()
        self.assertTrue(mission.start(plan, params, now))
        self.assertIsNotNone(mission.tick(now + 0.05))
        self.assertGreater(len(anafi.sent), 0)

        glitch_lat, glitch_lon, _ = ned_to_llh(22.627300, 120.301400, 2.0, 50.0, 0.0, -12.0)
        anafi.state.gps_latitude_deg = glitch_lat
        anafi.state.gps_longitude_deg = glitch_lon
        mission.tick(now + 0.10)
        self.assertFalse(mission.active)
        self.assertIn("gps_glitch", mission.reason)
        self.assertGreaterEqual(anafi.clears, 1)

        anafi.state.gps_latitude_deg = 22.627300
        anafi.state.gps_longitude_deg = 120.301400
        self.assertTrue(mission.start(plan, params, now + 0.2))
        anafi.pilot_sticks = True
        anafi.state.control_owner = "SKYCONTROLLER"
        mission.tick(now + 0.25)
        self.assertFalse(mission.active)
        self.assertEqual(mission.reason, "pilot_override")


class OperatorGpsControllerHeadlessTest(unittest.TestCase):
    def _make_fake_app(self, backend):
        dispatched: list[tuple[str, dict]] = []
        cancelled_auto: list[str] = []
        logs: list[str] = []

        class _Coordinator:
            def dispatch(self, cmd: str, payload: dict) -> bool:
                dispatched.append((cmd, payload))
                return True

        app = SimpleNamespace(
            backend=backend,
            _nudge_keys_held={"w"},
            _nudge_buttons_held={"前"},
            _is_live_backend=lambda: bool(getattr(backend, "is_live", False)),
            _cancel_integrated_auto=cancelled_auto.append,
            _reset_virtual_sticks=lambda: None,
            _get_command_coordinator=_Coordinator,
            write_log=logs.append,
        )
        ctrl = OperatorGpsController(app)
        app._gps_controller = ctrl
        return app, ctrl, dispatched, cancelled_auto, logs

    def test_manual_to_pc_handoff_and_mutual_exclusion(self) -> None:
        anafi = _FakeGpsLiveAnafi(pilot_sticks=True)
        _app, ctrl, dispatched, cancelled_auto, _logs = self._make_fake_app(anafi)
        wp = ned_to_llh(22.627300, 120.301400, 2.0, 20.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        params = NavParams()

        self.assertTrue(ctrl.start_mission(plan, params))
        self.assertEqual(cancelled_auto, ["switch_to_gps_nav"])
        self.assertTrue(ctrl.pending_pc_handoff)
        self.assertEqual(dispatched, [("pc_control", {})])

        # Stale pulse token must cancel handoff safely
        anafi._pulse_token = 99
        ctrl.on_backend_command_finished("pc_control", True, None)
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.pending_pc_handoff)

        # Matching token with PC control granted starts GPS mission
        self.assertTrue(ctrl.start_mission(plan, params))
        anafi.pilot_sticks = False
        anafi.state.control_owner = "PC"
        ctrl.on_backend_command_finished("pc_control", True, None)
        self.assertTrue(ctrl.active)

        # Stick deflection during active GPS mission cancels and dispatches manual
        anafi.stick_deflected = True
        ctrl.tick(time.monotonic())
        self.assertFalse(ctrl.active)
        self.assertEqual(dispatched[-1], ("manual", {}))

    def test_blocks_launch_while_switching_or_shutting_down(self) -> None:
        backend = DroneBackend()
        app, ctrl, _dispatched, _cancelled_auto, _logs = self._make_fake_app(backend)
        app._site_switching = True
        wp = ned_to_llh(22.627300, 120.301400, 2.0, 20.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        self.assertFalse(ctrl.start_mission(plan, NavParams()))
        self.assertIsNone(ctrl.open_planner())

        app._site_switching = False
        app._shutdown_in_progress = True
        self.assertFalse(ctrl.start_mission(plan, NavParams()))


class CliAndSatelliteTilesTest(unittest.TestCase):
    def test_cli_reader_sim_writes_csv_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "cli.csv"
            jsonl_p = Path(tmp) / "cli.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "anafi_gps_reader.py"),
                    "--sim",
                    "--count",
                    "3",
                    "--hz",
                    "50",
                    "--csv",
                    str(csv_p),
                    "--jsonl",
                    str(jsonl_p),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("FIX", proc.stdout)
            with csv_p.open(encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 3)
            self.assertEqual(len(jsonl_p.read_text(encoding="utf-8").splitlines()), 3)

    def test_web_mercator_round_trip_and_scale(self) -> None:
        for lat, lon in ((22.627300, 120.301400), (25.033964, 121.564468), (23.570000, 119.580000)):
            for z in (12, 16, 18, 19):
                wx, wy = lat_lon_to_world_px(lat, lon, z)
                lat2, lon2 = world_px_to_lat_lon(wx, wy, z)
                self.assertAlmostEqual(lat2, lat, delta=1e-6)
                self.assertAlmostEqual(lon2, lon, delta=1e-6)
        mpp = meters_per_pixel(22.627300, 18)
        self.assertGreater(mpp, 0.50)
        self.assertLess(mpp, 0.60)

    def test_tile_manager_disk_cache_stitching_and_prefetch_offline(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            mgr = SatelliteTileManager(cache_dir=Path(tmp), enable_network=False)
            try:
                lat, lon, z = 22.627300, 120.301400, 18
                tx, ty = lat_lon_to_tile_xy(lat, lon, z)
                tile_path = Path(tmp) / "nlsc_photo_mix" / str(z) / str(tx) / f"{ty}.img"
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (TILE_SIZE, TILE_SIZE), (30, 140, 210)).save(
                    tile_path, format="PNG"
                )

                img, loaded, total = mgr.compose_viewport("nlsc_photo_mix", lat, lon, z, 256, 256)
                self.assertEqual(img.size, (256, 256))
                self.assertGreaterEqual(loaded, 1)
                self.assertGreaterEqual(total, 1)
                self.assertEqual(img.getpixel((128, 128)), (30, 140, 210))

                queued = mgr.prefetch_region("nlsc_photo2", lat, lon, (17, 18), 80.0)
                self.assertGreaterEqual(queued, 2)
            finally:
                mgr.close()

    def test_tile_manager_latches_offline_on_network_policy_denial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SatelliteTileManager(cache_dir=Path(tmp), enable_network=True)
            try:
                with mock.patch(
                    "urllib.request.urlopen",
                    side_effect=PermissionError("offline network policy blocked destination"),
                ):
                    mgr._download_worker(
                        ("esri_imagery", 18, 1, 1),
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/1/1",
                    )
                self.assertTrue(mgr.network_blocked)
                self.assertIsNone(mgr.get_tile("esri_imagery", 18, 2, 2))
            finally:
                mgr.close()


@unittest.skipUnless(_display_available(), "operator UI tests need a usable display")
class OperatorGpsUiIntegrationTest(unittest.TestCase):
    def _open_operator_and_offline_planner(self, backend):
        from gps_planner_ui import GpsMissionPlannerWindow

        operator = app_module.OperatorApp(backend, np.zeros((1, 6), dtype=np.float32))
        self.addCleanup(_destroy_operator, operator)
        planner = GpsMissionPlannerWindow(operator, enable_tile_network=False)
        operator._gps_ctrl()._planner_window = planner
        self.addCleanup(planner.close)
        return operator, planner

    def test_ui_button_canvas_click_sim_flight_and_hover_cancels_gps(self) -> None:
        operator, planner = self._open_operator_and_offline_planner(DroneBackend())
        operator.update_idletasks()
        operator.update()
        self.assertTrue(operator.gps_planner_button.winfo_viewable())

        planner.provider_var.set(PROVIDER_OPTIONS[2][1])
        planner._on_provider_changed()
        self.assertEqual(planner._active_provider_key(), "esri_imagery")
        planner._adjust_zoom(-1)
        self.assertEqual(planner._effective_zoom(), 17)
        planner._adjust_zoom(+1)
        self.assertEqual(planner._effective_zoom(), 18)

        cw, ch = planner._last_canvas_size
        item = planner.add_waypoint_at_canvas_xy(cw * 0.5 + 80.0, ch * 0.5 - 60.0)
        self.assertEqual(len(planner.plan.items), 1)
        dist = haversine_distance_m(22.627300, 120.301400, item.latitude_deg, item.longitude_deg)
        self.assertGreater(dist, 40.0)
        self.assertLess(dist, 80.0)

        planner.start_gps_mission()
        self.assertTrue(operator._gps().active)
        for _ in range(5):
            operator._gps_ctrl().tick(time.monotonic())
            time.sleep(0.01)

        operator.send("hover")
        self.assertFalse(operator._gps().active)

    def test_ui_planner_home_adopts_first_live_fix_once(self) -> None:
        anafi = _FakeGpsLiveAnafi()
        anafi.state.flight_state = "landed"
        anafi.state.gps_fixed = False
        _operator, planner = self._open_operator_and_offline_planner(anafi)
        planner.refresh_live_state()
        self.assertEqual(planner._home_tuple()[:2], (22.6273, 120.3014))

        anafi.state.gps_fixed = True
        anafi.state.gps_latitude_deg, anafi.state.gps_longitude_deg = 24.5, 121.5
        planner.refresh_live_state()
        self.assertEqual(planner._home_tuple()[:2], (24.5, 121.5))
        self.assertEqual((planner._map_center_lat, planner._map_center_lon), (24.5, 121.5))

        anafi.state.gps_latitude_deg = 24.6
        planner.refresh_live_state()
        self.assertEqual(planner._home_tuple()[:2], (24.5, 121.5))

    def test_ui_planner_first_fix_keeps_operator_home_and_panned_map(self) -> None:
        anafi = _FakeGpsLiveAnafi()
        anafi.state.flight_state = "landed"
        anafi.state.gps_fixed = False
        _op1, edited = self._open_operator_and_offline_planner(anafi)
        edited.home_lat_var.set("25.000000")
        _op2, panned = self._open_operator_and_offline_planner(anafi)
        panned._map_center_lat = 23.0

        anafi.state.gps_fixed = True
        anafi.state.gps_latitude_deg = 24.5
        edited.refresh_live_state()
        panned.refresh_live_state()
        self.assertEqual(edited._home_tuple()[0], 25.0)
        self.assertEqual(panned._home_tuple()[0], 24.5)
        self.assertEqual(panned._map_center_lat, 23.0)

    def test_ui_planner_opened_airborne_uses_fresh_takeoff_home(self) -> None:
        anafi = _FakeGpsLiveAnafi()
        anafi._home_latitude_deg = 20.0
        anafi.state.gps_latitude_deg = 22.6280

        def refresh_home() -> bool:
            anafi._home_latitude_deg = 22.6273
            anafi.state.home_valid = True
            return True

        anafi._refresh_home_state = refresh_home
        _op1, planner = self._open_operator_and_offline_planner(anafi)
        self.assertEqual(planner._home_tuple(), (22.6273, 120.3014, 2.0))

        def refresh_invalid() -> bool:
            anafi.state.home_valid = False
            return False

        anafi._refresh_home_state = refresh_invalid
        _op2, planner2 = self._open_operator_and_offline_planner(anafi)
        self.assertEqual(planner2._home_tuple()[0], 22.628)

    def test_ui_live_stick_override_cancels_gps_mission(self) -> None:
        anafi = _FakeGpsLiveAnafi(pilot_sticks=False)
        operator, _planner = self._open_operator_and_offline_planner(anafi)
        wp = ned_to_llh(22.627300, 120.301400, 2.0, 20.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        self.assertTrue(operator.start_gps_mission(plan, NavParams()))
        self.assertTrue(operator._gps().active)

        anafi.stick_deflected = True
        operator.tick()
        self.assertFalse(operator._gps().active)
        self.assertTrue(any(cmd.action is ControlAction.MANUAL for cmd in anafi.commands))


RIVER_SITE_PROFILE = ROOT / "地圖檔" / "場域" / "river_site" / "site_profile.json"
RIVER_SITE_ROUTE = (
    ROOT / "地圖檔" / "場域" / "river_site" / "routes" / "flight_route_20261004_141411_5ce6ab62.json"
)


class BarometerAndWaypointHandoffTest(unittest.TestCase):
    def test_barometer_altitude_takes_priority_over_gps_altitude_offset_and_sentinel(self) -> None:
        now_ns = time.monotonic_ns()
        st = SimpleNamespace(
            mode="LIVE",
            gps_fixed=True,
            gps_satellites=12,
            gps_latitude_deg=22.627300,
            gps_longitude_deg=120.301400,
            gps_altitude_m=42.0,  # +30m GPS AMSL offset vs barometer
            drone_altitude_m=12.0,
            altitude_m=12.0,
            altitude_mono_ns=now_ns,
            gps_read_mono_ns=now_ns,
            telemetry_read_mono_ns=now_ns,
        )
        fix = read_gps_fix(st, now_ns * 1e-9)
        self.assertAlmostEqual(fix.effective_baro_altitude_m or 0.0, 12.0)

        # LIVE state without barometer readback must NOT invent 0.0m altitude
        st.drone_altitude_m = None
        st.altitude_mono_ns = None
        fix_missing_baro = read_gps_fix(st, now_ns * 1e-9)
        self.assertIsNone(fix_missing_baro.effective_baro_altitude_m)

        anafi = _FakeGpsLiveAnafi()
        wp = ned_to_llh(22.627300, 120.301400, 2.0, 20.0, 0.0, -12.0)
        plan = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp[0], wp[1], 12.0)])
        mission = LiveGpsMission(anafi)
        now = time.monotonic()

        anafi.state.drone_altitude_m = None
        self.assertFalse(mission.start(plan, NavParams(), now))
        self.assertIn("氣壓計", mission.reason)

        anafi.state.drone_altitude_m = 10.0
        anafi.state.altitude_mono_ns = int((now - 5.0) * 1e9)
        self.assertFalse(mission.start(plan, NavParams(), now))
        self.assertIn("氣壓計", mission.reason)

    def test_waypoint_switch_to_map_persistence_validation_and_closed_loop(self) -> None:
        origin = (22.627300, 120.301400, 2.0)
        wp1 = ned_to_llh(*origin, 14.0, 0.0, -12.0)
        wp2 = ned_to_llh(*origin, 30.0, 0.0, -12.0)
        plan = MissionPlan(
            items=[
                WaypointItem(
                    MissionCommand.WAYPOINT,
                    wp1[0],
                    wp1[1],
                    12.0,
                    switch_to_map_localization=True,
                ),
                WaypointItem(MissionCommand.WAYPOINT, wp2[0], wp2[1], 12.0),
            ]
        )
        parsed_wpl = MissionPlan.from_qgc_wpl(plan.to_qgc_wpl(*origin))
        self.assertTrue(parsed_wpl.items[0].switch_to_map_localization)
        self.assertFalse(parsed_wpl.items[1].switch_to_map_localization)

        parsed_json = MissionPlan.from_json_dict(plan.to_json_dict())
        self.assertTrue(parsed_json.items[0].switch_to_map_localization)
        self.assertFalse(parsed_json.items[1].switch_to_map_localization)

        bad_plan = MissionPlan(
            items=[
                WaypointItem(
                    MissionCommand.RTL, origin[0], origin[1], 15.0, switch_to_map_localization=True
                )
            ]
        )
        self.assertTrue(any("不支援到點切換建圖定位" in e for e in bad_plan.validate(origin[0], origin[1], NavParams())))

        # Closed-loop: GPS flies to WP1 with a huge bogus gps_altitude_m=500.0 while baro tracks correctly
        backend = DroneBackend()
        plant = SimulatedGpsPlant(
            backend, home_lat=origin[0], home_lon=origin[1], home_alt_amsl_m=origin[2], initial_alt_m=10.0
        )
        params = NavParams(wpnav_speed_mps=3.0, wpnav_radius_m=2.0)
        nav = WaypointNavigator(plan, origin[0], origin[1], origin[2], params)
        nav.start(read_gps_fix(backend.state, time.monotonic()))
        now = time.monotonic()
        for _ in range(900):
            now += 0.05
            backend.state.gps_altitude_m = 500.0  # bogus GPS altitude must be ignored
            out = nav.step(read_gps_fix(backend.state, now), 0.05)
            if out.phase == "handoff_map_localization":
                break
            plant.step((out.roll, out.pitch, out.yaw, out.gaz), 0.05, params)

        self.assertEqual(nav.phase, "handoff_map_localization")
        self.assertLess(math.hypot(plant.pos_ned[0] - 14.0, plant.pos_ned[1]), 2.5)
        self.assertAlmostEqual(-plant.pos_ned[2], 12.0, delta=1.1)


@unittest.skipUnless(
    _display_available() and RIVER_SITE_PROFILE.is_file() and RIVER_SITE_ROUTE.is_file(),
    "requires X display and local river_site assets",
)
class RiverSiteBidirectionalSwitchingTest(unittest.TestCase):
    def _open_river_operator(self):
        from gps_planner_ui import GpsMissionPlannerWindow
        from real_path_follow_controller import capture_mission_route_snapshot
        from site_profile import load_site_profile

        profile = load_site_profile(RIVER_SITE_PROFILE)
        map_frame = app_module.resolve_site_map_frame(profile)
        route_sha = profile.asset_sha256.route_json
        if RIVER_SITE_ROUTE.name == "flight_route_20261004_141411_5ce6ab62.json":
            import hashlib

            route_sha = hashlib.sha256(RIVER_SITE_ROUTE.read_bytes()).hexdigest()
        snapshot = capture_mission_route_snapshot(
            RIVER_SITE_ROUTE,
            expected_sha256=route_sha,
            expected_site_id=profile.site_id,
            expected_coordinate_frame_id=profile.flight.coordinate_frame_id,
            map_frame=map_frame,
        )
        backend = DroneBackend()
        backend.state.flight_state = "hovering"

        operator = app_module.OperatorApp(
            backend,
            np.zeros((1, 6), dtype=np.float32),
            site_id=profile.site_id,
            site_profile_path=RIVER_SITE_PROFILE,
            mission_route_snapshot=snapshot,
        )
        self.addCleanup(_destroy_operator, operator)
        # Stub feed startup so unit test never launches GPU localizer subprocess.
        operator._begin_inspection_feed = lambda: setattr(operator, "inspecting", True) or True
        planner = GpsMissionPlannerWindow(operator, enable_tile_network=False)
        operator._gps_ctrl()._planner_window = planner
        self.addCleanup(planner.close)
        return operator, planner, backend

    def test_river_site_waypoint_auto_handoff_bidirectional_switch_and_stick_override(self) -> None:
        operator, planner, backend = self._open_river_operator()
        origin = (22.627300, 120.301400, 2.0)
        wp1 = ned_to_llh(*origin, 4.0, 0.0, -10.0)
        wp2 = ned_to_llh(*origin, 25.0, 0.0, -10.0)
        params = NavParams(wpnav_speed_mps=3.0, wpnav_radius_m=2.5, wp_alt_tolerance_m=1.5)
        planner.plan = MissionPlan(
            items=[
                WaypointItem(
                    MissionCommand.WAYPOINT,
                    wp1[0],
                    wp1[1],
                    10.0,
                    switch_to_map_localization=True,
                ),
                WaypointItem(MissionCommand.WAYPOINT, wp2[0], wp2[1], 10.0),
            ]
        )
        planner.params = params
        planner.speed_var.set("3.0")
        planner.radius_var.set("2.5")
        planner.alt_var.set("10.0")
        planner._refresh_table_and_canvas()

        # 1. Start GPS flight toward WP1 (with switch_to_map_localization=True); verify auto handoff
        self.assertTrue(operator.start_gps_mission(planner.plan, params, home=origin))
        self.assertTrue(operator._gps().active)
        t = time.monotonic()
        for _ in range(300):
            t += 0.05
            operator._gps_ctrl().tick(t)
            if not operator._gps().active:
                break
        self.assertFalse(operator._gps().active)
        self.assertTrue(operator.inspecting)
        self.assertTrue(operator._integrated_auto_active())
        self.assertTrue(backend.route_test_plant.active)

        # 2. Switch directly from river-site map localization AUTO back to GPS flight anytime
        wp_far = ned_to_llh(*origin, 18.0, 8.0, -11.0)
        gps_plan_2 = MissionPlan(items=[WaypointItem(MissionCommand.WAYPOINT, wp_far[0], wp_far[1], 11.0)])
        self.assertTrue(operator.start_gps_mission(gps_plan_2, params, home=origin))
        self.assertFalse(operator._integrated_auto_active())
        self.assertTrue(operator._gps().active)
        self.assertFalse(backend.route_test_plant.pilot_sticks)

        # 3. Switch directly from active GPS flight back to river-site map localization via UI button
        operator._gps_ctrl().tick(t + 0.05)
        self.assertTrue(operator._gps().active)
        planner.switch_to_map_button.invoke()
        self.assertFalse(operator._gps().active)
        self.assertTrue(operator.inspecting)
        self.assertTrue(operator._integrated_auto_active())

        # 4. Pilot stick override immediately stops active river-site AUTO / GPS and returns manual control
        backend.route_test_plant.pilot_sticks = True
        coord = operator._integrated_autonomy
        self.assertIsNotNone(coord)
        coord.join(timeout=1.5)
        operator._drain_integrated_autonomy_events()
        self.assertFalse(operator._integrated_auto_active())

        # Also verify stick deflection blocks automatic GPS->map handoff
        backend.stick_deflected = True
        self.assertFalse(operator.start_gps_mission(gps_plan_2, params, home=origin))
        self.assertFalse(operator.switch_to_map_localization())


if __name__ == "__main__":
    unittest.main()
