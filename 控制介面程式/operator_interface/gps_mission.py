"""Safety bridge between ArduPilot GPS navigation and Parrot ANAFI live/sim backends."""

from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Any
from uuid import uuid4

from ardupilot_nav import (
    MissionCommand,
    MissionPlan,
    NavOutput,
    NavParams,
    WaypointItem,
    WaypointNavigator,
)
from gps_telemetry import (
    GpsFix,
    haversine_distance_m,
    ned_to_llh,
    read_gps_fix,
    wrap_pi,
)

MAX_AUTONOMOUS_STICK_RATIO_PCT = 80
TELEMETRY_FUTURE_SKEW_TOLERANCE_S = 0.05
GPS_AUTHORITY_MIN_PCT = 5
GPS_AUTHORITY_MAX_PCT = 45
GPS_AUTHORITY_DEFAULT_PCT = 20
GPS_TELEMETRY_MAX_AGE_S = 1.0
GPS_GLITCH_MIN_JUMP_M = 15.0
GPS_GLITCH_SPEED_MPS = 30.0


def _fresh(now: float, stamp_ns: int | None, limit: float) -> bool:
    if stamp_ns is None or not math.isfinite(now):
        return False
    age_s = now - stamp_ns * 1e-9
    return -TELEMETRY_FUTURE_SKEW_TOLERANCE_S <= age_s <= limit


def sticks_deflected(backend: Any, *, allow_manual_handoff: bool) -> bool:
    """Return True when the SkyController stick monitor or override flags pilot input."""
    monitor = getattr(backend, "_stick_monitor", None)
    is_active = getattr(monitor, "is_active", None)
    if callable(is_active):
        try:
            return bool(is_active())
        except Exception:
            return True
    if hasattr(backend, "stick_deflected"):
        return bool(getattr(backend, "stick_deflected"))
    if allow_manual_handoff:
        return False
    override = getattr(backend, "pilot_override_active", None)
    return bool(override()) if callable(override) else False


def _clamp_gps_authority(value: int) -> int:
    max_pct = min(GPS_AUTHORITY_MAX_PCT, MAX_AUTONOMOUS_STICK_RATIO_PCT - 1)
    return max(GPS_AUTHORITY_MIN_PCT, min(max_pct, int(value)))


def effective_fence_limits(backend: Any, params: NavParams) -> tuple[float, float]:
    """Clamp ArduPilot fence limits to the drone's firmware geofence limits when present."""
    state = getattr(backend, "state", None)
    fw_dist = getattr(state, "max_distance_m", None)
    fw_alt = getattr(state, "max_altitude_m", None)
    radius = float(params.fence_radius_m)
    alt_max = float(params.fence_alt_max_m)
    if isinstance(fw_dist, (int, float)) and math.isfinite(fw_dist) and fw_dist > 0.0:
        radius = min(radius, float(fw_dist))
    if isinstance(fw_alt, (int, float)) and math.isfinite(fw_alt) and fw_alt > 0.0:
        alt_max = min(alt_max, float(fw_alt))
    return radius, alt_max


def resolve_home_location(
    backend: Any,
    fix: GpsFix,
    override_home: tuple[float, float, float] | None = None,
) -> tuple[float, float, float] | None:
    """Resolve (lat, lon, amsl_alt) Home origin from override, backend, or live fix."""
    if override_home is not None:
        return override_home
    hlat = getattr(backend, "_home_latitude_deg", None)
    hlon = getattr(backend, "_home_longitude_deg", None)
    halt = getattr(backend, "_home_altitude_m", None)
    if (
        isinstance(hlat, (int, float))
        and isinstance(hlon, (int, float))
        and math.isfinite(hlat)
        and math.isfinite(hlon)
        and abs(float(hlat)) > 1e-8
    ):
        alt = float(halt) if isinstance(halt, (int, float)) and math.isfinite(halt) else 0.0
        return (float(hlat), float(hlon), alt)
    if fix.valid_coordinates and fix.latitude_deg is not None and fix.longitude_deg is not None:
        return (
            float(fix.latitude_deg),
            float(fix.longitude_deg),
            0.0 if fix.altitude_amsl_m is None else float(fix.altitude_amsl_m),
        )
    return None


def _backend_control_blocker(
    backend: Any, *, allow_manual_handoff: bool
) -> str | None:
    if not getattr(backend, "is_live", False) or not getattr(backend, "_connection_ready", False):
        return "等待 ANAFI 真機串流連線"
    state = backend.state
    if backend.via_skycontroller() and not backend._stick_monitor_ready():
        return "SkyController 3 搖桿監視器未就緒（無法保證動搖桿接管）"
    if sticks_deflected(backend, allow_manual_handoff=allow_manual_handoff):
        return "偵測到搖桿正在操作，維持手動模式"
    if not allow_manual_handoff and (
        getattr(state, "control_owner", None) != "PC" or backend.pilot_override_active()
    ):
        return "搖桿手動控制中"
    return None


def _flight_health_blocker(backend: Any, now: float, *, starting: bool) -> str | None:
    state = backend.state
    if (
        getattr(backend, "runtime_safety_latched", False)
        or getattr(backend, "_shutdown_latched", False)
        or getattr(backend, "maneuver_in_progress", None) is not None
        or not getattr(state, "link_ok", False)
    ):
        return "飛控安全事件、起降或斷線，GPS 導航停止"
    flight_state = str(getattr(state, "flight_state", "")).rsplit(".", 1)[-1].lower()
    if flight_state not in {"hovering", "flying"}:
        return "請先由操作員起飛並懸停於空中"
    if not _fresh(now, getattr(state, "telemetry_read_mono_ns", None), GPS_TELEMETRY_MAX_AGE_S):
        return "飛控遙測過期"
    baro = getattr(state, "drone_altitude_m", None)
    try:
        baro_ok = baro is not None and math.isfinite(float(baro))
    except (TypeError, ValueError, OverflowError):
        baro_ok = False
    if not baro_ok:
        return "等待機體氣壓計高度讀回"
    alt_ns = getattr(state, "altitude_mono_ns", None)
    if alt_ns is not None and not _fresh(now, alt_ns, GPS_TELEMETRY_MAX_AGE_S):
        return "機體氣壓計高度遙測過期"
    battery = getattr(state, "battery_pct", -1.0)
    if getattr(state, "battery_mono_ns", None) is None or not 20.0 <= float(battery) <= 100.0:
        return "電量未確認或低於 20%"
    if starting and (
        getattr(backend, "_nudge_held", set()) or backend._magnetometer_control_error() is not None
    ):
        return "請放開微移或完成羅盤校正"
    return None


def _gps_and_plan_blocker(
    backend: Any,
    now: float,
    plan: MissionPlan | None,
    params: NavParams,
    home: tuple[float, float, float] | None,
) -> str | None:
    fix = read_gps_fix(backend.state, now)
    if not fix.has_fix:
        return "等待 ANAFI GPS 有效定位 (no fix)"
    if fix.satellites is not None and fix.satellites < params.min_satellites:
        return f"GPS 衛星數不足 ({fix.satellites} < {params.min_satellites})"
    h_acc = fix.horizontal_accuracy_m
    if h_acc is not None and h_acc > params.max_gps_accuracy_m:
        return f"GPS 水平精度不足 (±{h_acc:.1f}m > ±{params.max_gps_accuracy_m:.1f}m)"
    if plan is None:
        return None
    eff_home = resolve_home_location(backend, fix, home)
    if eff_home is None:
        return "無法確認 Home 起飛點座標"
    eff_r, eff_alt = effective_fence_limits(backend, params)
    eff_params = replace(params, fence_radius_m=eff_r, fence_alt_max_m=eff_alt)
    errors = plan.validate(eff_home[0], eff_home[1], eff_params)
    return errors[0] if errors else None


def gps_mission_blocker(
    backend: Any,
    now: float,
    plan: MissionPlan | None,
    params: NavParams,
    *,
    starting: bool = False,
    allow_manual_handoff: bool = False,
    home: tuple[float, float, float] | None = None,
) -> str | None:
    """Validate ANAFI hardware, SkyController sticks, GPS fix, and geofence before/during flight."""
    return (
        _backend_control_blocker(backend, allow_manual_handoff=allow_manual_handoff)
        or _flight_health_blocker(backend, now, starting=starting)
        or _gps_and_plan_blocker(backend, now, plan, params, home)
    )


class LiveGpsMission:
    """Operator-started autonomous GPS waypoint execution bound to one PC epoch."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self._authority_pct = GPS_AUTHORITY_DEFAULT_PCT
        self._active = False
        self._reason = "idle"
        self._epoch: int | None = None
        self._run_id = ""
        self._plan: MissionPlan | None = None
        self._params = NavParams()
        self._home: tuple[float, float, float] | None = None
        self._navigator: WaypointNavigator | None = None
        self._last_tick_s: float | None = None
        self._last_fix_coords: tuple[float, float] | None = None
        self._last_fix_time: float | None = None
        self._last_wp_logged: int = -1
        self.last_output: NavOutput | None = None
        self.trail_ned: list[tuple[float, float, float]] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def home(self) -> tuple[float, float, float] | None:
        return self._home

    @property
    def authority_pct(self) -> int:
        return self._authority_pct

    @authority_pct.setter
    def authority_pct(self, value: int) -> None:
        self._authority_pct = _clamp_gps_authority(value)

    @property
    def navigator(self) -> WaypointNavigator | None:
        return self._navigator

    def _is_pilot_override(self) -> bool:
        if sticks_deflected(self.backend, allow_manual_handoff=False):
            return True
        if getattr(self.backend, "pilot_sticks", False):
            return True
        if self._epoch is not None and getattr(self.backend, "_pulse_token", None) != self._epoch:
            return True
        return getattr(self.backend.state, "control_owner", None) != "PC"

    def _log_event(self, event: str, **fields: Any) -> None:
        logs = getattr(self.backend, "session_logs", None)
        if logs is not None:
            try:
                logs.command(event, **fields)
            except Exception:
                pass

    def blocker(
        self,
        now: float,
        plan: MissionPlan | None,
        params: NavParams,
        *,
        starting: bool = False,
        allow_manual_handoff: bool = False,
        home: tuple[float, float, float] | None = None,
    ) -> str | None:
        if self._active and self._is_pilot_override():
            return "偵測到搖桿動作，已強制切回手動模式"
        return gps_mission_blocker(
            self.backend,
            now,
            plan,
            params,
            starting=starting,
            allow_manual_handoff=allow_manual_handoff,
            home=home or self._home,
        )

    def start(
        self,
        plan: MissionPlan,
        params: NavParams,
        now: float,
        *,
        home: tuple[float, float, float] | None = None,
    ) -> bool:
        if self._active:
            return False
        fix = read_gps_fix(self.backend.state, now)
        eff_home = resolve_home_location(self.backend, fix, home)
        reason = self.blocker(now, plan, params, starting=True, home=eff_home)
        if reason is not None:
            self.cancel(reason)
            return False
        assert eff_home is not None

        eff_r, eff_alt = effective_fence_limits(self.backend, params)
        eff_params = replace(params, fence_radius_m=eff_r, fence_alt_max_m=eff_alt)

        nav = WaypointNavigator(plan, eff_home[0], eff_home[1], eff_home[2], eff_params)
        try:
            nav.start(fix)
        except ValueError as exc:
            self.cancel(str(exc))
            return False

        self._epoch = getattr(self.backend, "_pulse_token", 0)
        self._run_id = f"gps-nav-{uuid4().hex}"
        self._plan = plan
        self._params = eff_params
        self._home = eff_home
        self._navigator = nav
        self._last_tick_s = now
        self._last_fix_coords = (float(fix.latitude_deg), float(fix.longitude_deg))
        self._last_fix_time = now
        self._last_wp_logged = 1
        self._active = True
        self._reason = "flying"
        self.last_output = None
        self.trail_ned = []
        self._log_event(
            "gps_mission_start",
            waypoints=len(plan.items),
            home=list(eff_home),
            authority_pct=self._authority_pct,
        )
        return True

    def start_rtl(
        self,
        params: NavParams,
        now: float,
        *,
        home: tuple[float, float, float] | None = None,
    ) -> bool:
        fix = read_gps_fix(self.backend.state, now)
        eff_home = resolve_home_location(self.backend, fix, home)
        if eff_home is None:
            self.cancel("無法確認 Home 起飛點座標")
            return False
        rtl_plan = MissionPlan(
            items=[
                WaypointItem(
                    command=MissionCommand.RTL,
                    latitude_deg=eff_home[0],
                    longitude_deg=eff_home[1],
                    altitude_m=params.rtl_alt_m,
                    label="RTL",
                )
            ]
        )
        if self._active:
            self.cancel("switch_to_rtl")
        return self.start(rtl_plan, params, now, home=eff_home)

    def cancel(self, reason: str = "stopped") -> None:
        was_active = self._active
        self._active = False
        self._reason = reason
        try:
            self.backend.clear_nudge_vector()
        except Exception:
            pass
        if was_active:
            self._log_event("gps_mission_stop", reason=reason)

    def _check_glitch_and_geofence(self, fix: GpsFix, now: float) -> str | None:
        assert fix.latitude_deg is not None and fix.longitude_deg is not None
        assert self._home is not None
        if self._last_fix_coords is not None and self._last_fix_time is not None:
            jump_m = haversine_distance_m(
                self._last_fix_coords[0],
                self._last_fix_coords[1],
                fix.latitude_deg,
                fix.longitude_deg,
            )
            dt_fix = max(0.05, now - self._last_fix_time)
            if jump_m > GPS_GLITCH_MIN_JUMP_M and (jump_m / dt_fix) > GPS_GLITCH_SPEED_MPS:
                return f"gps_glitch:{jump_m:.1f}m"
        self._last_fix_coords = (fix.latitude_deg, fix.longitude_deg)
        self._last_fix_time = now

        dist_home = haversine_distance_m(
            self._home[0], self._home[1], fix.latitude_deg, fix.longitude_deg
        )
        eff_r, eff_alt = effective_fence_limits(self.backend, self._params)
        baro_alt = fix.effective_baro_altitude_m
        if baro_alt is None:
            return "baro_altitude_unavailable"
        if dist_home > eff_r + 2.0 or baro_alt > eff_alt + 2.0:
            return "geofence_breach"
        return None

    def _record_trail_and_progress(self, fix: GpsFix, out: NavOutput) -> None:
        assert self._navigator is not None
        cur_ned = self._navigator._fix_to_ned(fix)
        if not self.trail_ned or (
            math.hypot(cur_ned[0] - self.trail_ned[-1][0], cur_ned[1] - self.trail_ned[-1][1]) >= 0.4
        ):
            self.trail_ned.append(cur_ned)
        if out.active_wp_index != self._last_wp_logged:
            self._last_wp_logged = out.active_wp_index
            self._log_event("gps_waypoint_progress", wp=out.active_wp_index, phase=out.phase)

    def tick(self, now: float) -> NavOutput | None:
        if not self._active or self._navigator is None or self._home is None:
            return None
        if self._is_pilot_override():
            self.cancel("pilot_override")
            return None
        reason = self.blocker(now, self._plan, self._params, starting=False, home=self._home)
        if reason is not None:
            self.cancel(reason)
            return None

        fix = read_gps_fix(self.backend.state, now)
        guard_err = self._check_glitch_and_geofence(fix, now)
        if guard_err is not None:
            self.cancel(guard_err)
            return None

        dt = 0.05 if self._last_tick_s is None else max(0.01, min(0.5, now - self._last_tick_s))
        self._last_tick_s = now
        out = self._navigator.step(fix, dt)
        self.last_output = out
        self._reason = out.phase
        self._record_trail_and_progress(fix, out)

        if out.phase in {"completed", "land_requested", "handoff_map_localization"}:
            self._active = False
            self._reason = out.phase
            try:
                self.backend.clear_nudge_vector()
            except Exception:
                pass
            self._log_event("gps_mission_complete", phase=out.phase)
            return out

        accepted = self.backend.set_nudge_vector(
            out.roll,
            out.pitch,
            out.yaw,
            out.gaz,
            authority_pct=self._authority_pct,
            auto_run_id=self._run_id,
        )
        if not accepted:
            self.cancel("rejected")
        return out


class SimulatedGpsPlant:
    """Closed-loop 3D multirotor kinematic simulator for offline GPS mission testing."""

    def __init__(
        self,
        backend: Any,
        *,
        home_lat: float = 22.627300,
        home_lon: float = 120.301400,
        home_alt_amsl_m: float = 2.0,
        initial_alt_m: float = 10.0,
        wind_ne_mps: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.backend = backend
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)
        self.home_alt_amsl_m = float(home_alt_amsl_m)
        self.pos_ned = [0.0, 0.0, -float(initial_alt_m)]
        self.vel_ned = [0.0, 0.0, 0.0]
        self.yaw_rad = 0.0
        self.wind_ne_mps = (float(wind_ne_mps[0]), float(wind_ne_mps[1]))
        self.last_cmd = (0.0, 0.0, 0.0, 0.0)
        self.trail_ned: list[tuple[float, float, float]] = [(0.0, 0.0, -float(initial_alt_m))]
        self.sync_state()

    def set_home(self, lat: float, lon: float, alt_amsl: float = 2.0) -> None:
        self.home_lat = float(lat)
        self.home_lon = float(lon)
        self.home_alt_amsl_m = float(alt_amsl)
        self.sync_state()

    def reset_to_home(self, alt_m: float = 10.0) -> None:
        self.pos_ned = [0.0, 0.0, -float(alt_m)]
        self.vel_ned = [0.0, 0.0, 0.0]
        self.yaw_rad = 0.0
        self.last_cmd = (0.0, 0.0, 0.0, 0.0)
        self.trail_ned = [(0.0, 0.0, -float(alt_m))]
        self.sync_state()

    def step(self, cmd: tuple[float, float, float, float], dt: float, params: NavParams) -> None:
        dt = max(1e-3, min(0.5, float(dt)))
        roll, pitch, yaw_cmd, gaz = cmd
        self.last_cmd = cmd

        v_right = roll * params.max_speed_for_full_stick_mps
        v_fwd = pitch * params.max_speed_for_full_stick_mps
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        vn_cmd = v_fwd * c - v_right * s
        ve_cmd = v_fwd * s + v_right * c
        v_up_cmd = gaz * params.max_vspeed_for_full_stick_mps
        yaw_rate = yaw_cmd * math.radians(max(5.0, params.max_yaw_rate_dps))

        tau_xy = 0.45
        tau_z = 0.35
        self.vel_ned[0] += ((vn_cmd + self.wind_ne_mps[0] - self.vel_ned[0]) / tau_xy) * dt
        self.vel_ned[1] += ((ve_cmd + self.wind_ne_mps[1] - self.vel_ned[1]) / tau_xy) * dt
        self.vel_ned[2] += ((-v_up_cmd - self.vel_ned[2]) / tau_z) * dt
        self.yaw_rad = wrap_pi(self.yaw_rad + yaw_rate * dt)

        for i in range(3):
            self.pos_ned[i] += self.vel_ned[i] * dt
        if self.pos_ned[2] > -0.2:
            self.pos_ned[2] = -0.2
            self.vel_ned[2] = min(0.0, self.vel_ned[2])

        cur = (self.pos_ned[0], self.pos_ned[1], self.pos_ned[2])
        if math.hypot(cur[0] - self.trail_ned[-1][0], cur[1] - self.trail_ned[-1][1]) >= 0.4:
            self.trail_ned.append(cur)
        self.sync_state()

    def sync_state(self) -> None:
        lat, lon, amsl = ned_to_llh(
            self.home_lat,
            self.home_lon,
            self.home_alt_amsl_m,
            self.pos_ned[0],
            self.pos_ned[1],
            self.pos_ned[2],
        )
        rel_alt = max(0.0, -self.pos_ned[2])
        gspeed = math.hypot(self.vel_ned[0], self.vel_ned[1])
        now_ns = time.monotonic_ns()
        st = self.backend.state
        st.gps_fixed = True
        st.gps_satellites = 12
        st.gps_latitude_deg = lat
        st.gps_longitude_deg = lon
        st.gps_altitude_m = amsl
        st.gps_latitude_accuracy_m = 1.2
        st.gps_longitude_accuracy_m = 1.2
        st.gps_altitude_accuracy_m = 1.5
        st.gps_read_mono_ns = now_ns
        st.telemetry_read_mono_ns = now_ns
        st.altitude_mono_ns = now_ns
        st.drone_altitude_m = rel_alt
        st.altitude_m = rel_alt
        st.agl_altitude_m = rel_alt
        st.att_yaw = self.yaw_rad
        st.speed_north_mps = self.vel_ned[0]
        st.speed_east_mps = self.vel_ned[1]
        st.speed_down_mps = self.vel_ned[2]
        st.ground_speed_mps = gspeed
        st.distance_from_home_m = math.hypot(self.pos_ned[0], self.pos_ned[1])
        if hasattr(self.backend, "target_altitude_m"):
            self.backend.target_altitude_m = rel_alt
        if not getattr(self.backend, "is_live", False):
            st.flight_state = "flying" if gspeed > 0.15 else "hovering"


class SimulatedGpsMission:
    """Offline simulation wrapper driving SimulatedGpsPlant with WaypointNavigator."""

    def __init__(self, backend: Any, plant: SimulatedGpsPlant | None = None) -> None:
        self.backend = backend
        self.plant = plant or SimulatedGpsPlant(backend)
        self._active = False
        self._reason = "idle"
        self._params = NavParams()
        self._plan: MissionPlan | None = None
        self._navigator: WaypointNavigator | None = None
        self._last_tick_s: float | None = None
        self._authority_pct = GPS_AUTHORITY_DEFAULT_PCT
        self.last_output: NavOutput | None = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def home(self) -> tuple[float, float, float]:
        return (self.plant.home_lat, self.plant.home_lon, self.plant.home_alt_amsl_m)

    @property
    def trail_ned(self) -> list[tuple[float, float, float]]:
        return self.plant.trail_ned

    @property
    def authority_pct(self) -> int:
        return self._authority_pct

    @authority_pct.setter
    def authority_pct(self, value: int) -> None:
        self._authority_pct = _clamp_gps_authority(value)

    @property
    def navigator(self) -> WaypointNavigator | None:
        return self._navigator

    def blocker(
        self,
        _now: float,
        plan: MissionPlan | None,
        params: NavParams,
        *,
        starting: bool = False,
        allow_manual_handoff: bool = False,
        home: tuple[float, float, float] | None = None,
    ) -> str | None:
        del starting, allow_manual_handoff
        if plan is not None:
            eff_home = home or self.home
            errors = plan.validate(eff_home[0], eff_home[1], params)
            if errors:
                return errors[0]
        return None

    def start(
        self,
        plan: MissionPlan,
        params: NavParams,
        now: float,
        *,
        home: tuple[float, float, float] | None = None,
    ) -> bool:
        if self._active:
            return False
        if home is not None:
            self.plant.set_home(home[0], home[1], home[2])
        self.plant.sync_state()
        fix = read_gps_fix(self.backend.state, now)
        nav = WaypointNavigator(
            plan,
            self.plant.home_lat,
            self.plant.home_lon,
            self.plant.home_alt_amsl_m,
            params,
        )
        try:
            nav.start(fix)
        except ValueError as exc:
            self.cancel(str(exc))
            return False

        self._plan = plan
        self._params = params
        self._navigator = nav
        self._last_tick_s = now
        self._active = True
        self._reason = "flying"
        self.last_output = None
        self.plant.trail_ned = [
            (self.plant.pos_ned[0], self.plant.pos_ned[1], self.plant.pos_ned[2])
        ]
        return True

    def start_rtl(
        self,
        params: NavParams,
        now: float,
        *,
        home: tuple[float, float, float] | None = None,
    ) -> bool:
        eff_home = home or self.home
        rtl_plan = MissionPlan(
            items=[
                WaypointItem(
                    command=MissionCommand.RTL,
                    latitude_deg=eff_home[0],
                    longitude_deg=eff_home[1],
                    altitude_m=params.rtl_alt_m,
                    label="RTL",
                )
            ]
        )
        if self._active:
            self.cancel("switch_to_rtl")
        return self.start(rtl_plan, params, now, home=eff_home)

    def cancel(self, reason: str = "stopped") -> None:
        self._active = False
        self._reason = reason
        self.plant.vel_ned = [0.0, 0.0, 0.0]
        self.plant.last_cmd = (0.0, 0.0, 0.0, 0.0)
        self.plant.sync_state()

    def tick(self, now: float) -> NavOutput | None:
        if not self._active or self._navigator is None:
            return None
        dt = 0.05 if self._last_tick_s is None else max(0.01, min(0.25, now - self._last_tick_s))
        self._last_tick_s = now
        fix = read_gps_fix(self.backend.state, now)
        out = self._navigator.step(fix, dt)
        self.last_output = out
        self._reason = out.phase
        if out.phase in {"completed", "land_requested", "handoff_map_localization"}:
            self._active = False
            self.plant.vel_ned = [0.0, 0.0, 0.0]
            self.plant.last_cmd = (0.0, 0.0, 0.0, 0.0)
            self.plant.sync_state()
            return out
        self.plant.step((out.roll, out.pitch, out.yaw, out.gaz), dt, self._params)
        return out
