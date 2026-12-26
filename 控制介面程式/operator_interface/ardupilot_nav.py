"""ArduPilot Copter-inspired GPS path planning, S-curve trajectory, and position control."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Any

from gps_telemetry import (
    GpsFix,
    bearing_rad,
    haversine_distance_m,
    llh_to_ned,
    ned_to_body_horizontal,
    ned_to_llh,
    wrap_360,
    wrap_pi,
)


class MissionCommand(IntEnum):
    """MAVLink-compatible mission item command IDs (AP_Mission subset)."""

    WAYPOINT = 16
    LOITER_TIME = 19
    RTL = 20
    LAND = 21
    SPLINE_WAYPOINT = 82
    DO_CHANGE_SPEED = 178


class YawBehavior(IntEnum):
    """ArduPilot WP_YAW_BEHAVIOR modes."""

    NEVER_CHANGE = 0
    FACE_NEXT_WP = 1
    FACE_NEXT_WP_EXCEPT_RTL = 2
    FACE_ALONG_GPS_COURSE = 3


@dataclass
class NavParams:
    """ArduPilot Copter AC_WPNav / AC_PosControl / Fence parameters."""

    wpnav_speed_mps: float = 2.0
    wpnav_speed_up_mps: float = 1.0
    wpnav_speed_dn_mps: float = 0.8
    wpnav_accel_mps2: float = 1.0
    wpnav_accel_z_mps2: float = 0.8
    wpnav_jerk_mps3: float = 2.0
    wpnav_radius_m: float = 2.0
    wp_alt_tolerance_m: float = 1.0
    wp_yaw_behavior: YawBehavior = YawBehavior.FACE_NEXT_WP
    rtl_alt_m: float = 15.0
    pos_xy_p: float = 0.8
    vel_xy_p: float = 0.55
    vel_xy_i: float = 0.08
    vel_xy_i_max: float = 0.35
    pos_z_p: float = 0.9
    vel_z_p: float = 0.6
    yaw_p: float = 1.6
    max_yaw_rate_dps: float = 45.0
    max_speed_for_full_stick_mps: float = 4.0
    max_vspeed_for_full_stick_mps: float = 2.0
    fence_radius_m: float = 100.0
    fence_alt_max_m: float = 50.0
    fence_alt_min_m: float = 1.5
    min_satellites: int = 6
    max_gps_accuracy_m: float = 10.0
    allow_auto_land: bool = False


@dataclass
class WaypointItem:
    """One mission item in AP_Mission format (relative altitude to Home)."""

    command: MissionCommand
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    hold_time_s: float = 0.0
    accept_radius_m: float | None = None
    yaw_deg: float | None = None
    speed_mps: float | None = None
    label: str = ""
    switch_to_map_localization: bool = False

    @property
    def is_navigation(self) -> bool:
        return self.command in {
            MissionCommand.WAYPOINT,
            MissionCommand.SPLINE_WAYPOINT,
            MissionCommand.LOITER_TIME,
            MissionCommand.RTL,
            MissionCommand.LAND,
        }

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "command": int(self.command),
            "command_name": self.command.name,
            "latitude_deg": float(self.latitude_deg),
            "longitude_deg": float(self.longitude_deg),
            "altitude_m": float(self.altitude_m),
            "hold_time_s": float(self.hold_time_s),
            "accept_radius_m": None if self.accept_radius_m is None else float(self.accept_radius_m),
            "yaw_deg": None if self.yaw_deg is None else float(self.yaw_deg),
            "speed_mps": None if self.speed_mps is None else float(self.speed_mps),
            "label": self.label,
            "switch_to_map_localization": bool(self.switch_to_map_localization),
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> WaypointItem:
        raw_cmd = data.get("command", MissionCommand.WAYPOINT)
        if isinstance(raw_cmd, str) and not raw_cmd.isdigit():
            cmd = MissionCommand[raw_cmd.strip().upper()]
        else:
            cmd = MissionCommand(int(raw_cmd))
        return cls(
            command=cmd,
            latitude_deg=float(data.get("latitude_deg", 0.0)),
            longitude_deg=float(data.get("longitude_deg", 0.0)),
            altitude_m=float(data.get("altitude_m", 10.0)),
            hold_time_s=float(data.get("hold_time_s", 0.0) or 0.0),
            accept_radius_m=(
                None if data.get("accept_radius_m") is None else float(data["accept_radius_m"])
            ),
            yaw_deg=None if data.get("yaw_deg") is None else float(data["yaw_deg"]),
            speed_mps=None if data.get("speed_mps") is None else float(data["speed_mps"]),
            label=str(data.get("label", "") or ""),
            switch_to_map_localization=bool(data.get("switch_to_map_localization", False)),
        )


def _point_in_polygon(lat: float, lon: float, polygon: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _validate_item_coordinates(idx: int, item: WaypointItem) -> str | None:
    if not (math.isfinite(item.latitude_deg) and -90.0 <= item.latitude_deg <= 90.0):
        return f"航點 #{idx} 緯度無效"
    if not (math.isfinite(item.longitude_deg) and -180.0 <= item.longitude_deg <= 180.0):
        return f"航點 #{idx} 經度無效"
    if abs(item.latitude_deg) < 1e-8 and abs(item.longitude_deg) < 1e-8:
        return f"航點 #{idx} 座標為 (0, 0)"
    return None


def _validate_item_altitude_and_land(
    idx: int, item: WaypointItem, params: NavParams
) -> list[str]:
    if item.command is MissionCommand.LAND:
        if not params.allow_auto_land:
            return [f"航點 #{idx} 為自動降落 (LAND)，目前未啟用自動降落"]
        return []
    if not math.isfinite(item.altitude_m):
        return [f"航點 #{idx} 高度無效"]
    if not (params.fence_alt_min_m <= item.altitude_m <= params.fence_alt_max_m):
        return [
            f"航點 #{idx} 高度 {item.altitude_m:.1f}m 超出圍欄 "
            f"[{params.fence_alt_min_m:.1f}, {params.fence_alt_max_m:.1f}]m"
        ]
    return []


@dataclass
class MissionPlan:
    """ArduPilot-style mission container with geofence validation and QGC WPL I/O."""

    items: list[WaypointItem] = field(default_factory=list)
    home: tuple[float, float, float] | None = None
    inclusion_polygon: list[tuple[float, float]] = field(default_factory=list)
    exclusion_polygons: list[list[tuple[float, float]]] = field(default_factory=list)

    def _validate_item_fences(
        self, idx: int, item: WaypointItem, home_lat: float, home_lon: float, params: NavParams
    ) -> list[str]:
        errors: list[str] = []
        dist_m = haversine_distance_m(home_lat, home_lon, item.latitude_deg, item.longitude_deg)
        if dist_m > params.fence_radius_m:
            errors.append(
                f"航點 #{idx} 距離 Home {dist_m:.1f}m 超出半徑圍欄 {params.fence_radius_m:.1f}m"
            )
        if len(self.inclusion_polygon) >= 3 and not _point_in_polygon(
            item.latitude_deg, item.longitude_deg, self.inclusion_polygon
        ):
            errors.append(f"航點 #{idx} 超出允許作業多邊形圍欄")
        for p_idx, poly in enumerate(self.exclusion_polygons, start=1):
            if len(poly) >= 3 and _point_in_polygon(item.latitude_deg, item.longitude_deg, poly):
                errors.append(f"航點 #{idx} 落入禁飛區 #{p_idx}")
        return errors

    def _validate_single_item(
        self, idx: int, item: WaypointItem, home_lat: float, home_lon: float, params: NavParams
    ) -> list[str]:
        unsupported_handoff = (
            item.switch_to_map_localization
            and item.command
            in {MissionCommand.DO_CHANGE_SPEED, MissionCommand.RTL, MissionCommand.LAND}
        )
        if unsupported_handoff:
            return [f"航點 #{idx} ({item.command.name}) 不支援到點切換建圖定位"]
        if item.command is MissionCommand.DO_CHANGE_SPEED:
            if item.speed_mps is None or not math.isfinite(item.speed_mps) or item.speed_mps <= 0.0:
                return [f"航點 #{idx} DO_CHANGE_SPEED 速度無效"]
            return []
        if item.command is MissionCommand.RTL:
            if not (params.fence_alt_min_m <= params.rtl_alt_m <= params.fence_alt_max_m):
                return [
                    f"RTL 高度 {params.rtl_alt_m:.1f}m 超出圍欄範圍 "
                    f"[{params.fence_alt_min_m:.1f}, {params.fence_alt_max_m:.1f}]m"
                ]
            return []
        coord_err = _validate_item_coordinates(idx, item)
        if coord_err is not None:
            return [coord_err]
        errors = _validate_item_altitude_and_land(idx, item, params)
        errors.extend(self._validate_item_fences(idx, item, home_lat, home_lon, params))
        return errors

    def validate(
        self,
        home_lat: float,
        home_lon: float,
        params: NavParams,
    ) -> list[str]:
        """Return human-readable validation errors, or [] if safe to execute."""
        if not self.items:
            return ["任務航點清單為空"]
        errors: list[str] = []
        if not any(item.is_navigation for item in self.items):
            errors.append("任務沒有任何導航航點")
        for idx, item in enumerate(self.items, start=1):
            errors.extend(self._validate_single_item(idx, item, home_lat, home_lon, params))
        return errors

    def summary(self, home_lat: float, home_lon: float, cruise_speed_mps: float = 2.0) -> dict[str, Any]:
        """Compute route distance, max range from Home, estimated duration, and per-leg info."""
        prev_lat, prev_lon, prev_alt = home_lat, home_lon, 0.0
        total_2d = 0.0
        total_3d = 0.0
        max_home_dist = 0.0
        legs: list[dict[str, Any]] = []
        active_speed = max(0.2, float(cruise_speed_mps))
        est_s = 0.0

        for idx, item in enumerate(self.items, start=1):
            if item.command is MissionCommand.DO_CHANGE_SPEED:
                if item.speed_mps and item.speed_mps > 0:
                    active_speed = float(item.speed_mps)
                continue
            target_lat = home_lat if item.command is MissionCommand.RTL else item.latitude_deg
            target_lon = home_lon if item.command is MissionCommand.RTL else item.longitude_deg
            target_alt = item.altitude_m if item.command is not MissionCommand.RTL else prev_alt
            d2d = haversine_distance_m(prev_lat, prev_lon, target_lat, target_lon)
            dz = target_alt - prev_alt
            d3d = math.hypot(d2d, dz)
            home_dist = haversine_distance_m(home_lat, home_lon, target_lat, target_lon)
            brg_deg = wrap_360(math.degrees(bearing_rad(prev_lat, prev_lon, target_lat, target_lon)))
            total_2d += d2d
            total_3d += d3d
            max_home_dist = max(max_home_dist, home_dist)
            est_s += (d3d / active_speed) + max(0.0, item.hold_time_s)
            legs.append(
                {
                    "index": idx,
                    "command": item.command.name,
                    "distance_2d_m": d2d,
                    "distance_3d_m": d3d,
                    "bearing_deg": brg_deg,
                    "home_distance_m": home_dist,
                }
            )
            prev_lat, prev_lon, prev_alt = target_lat, target_lon, target_alt

        return {
            "waypoint_count": len(self.items),
            "total_2d_m": total_2d,
            "total_3d_m": total_3d,
            "max_home_distance_m": max_home_dist,
            "estimated_duration_s": est_s,
            "legs": legs,
        }

    def to_qgc_wpl(
        self, home_lat: float | None = None, home_lon: float | None = None, home_alt: float = 0.0
    ) -> str:
        """Export mission in QGroundControl WPL 110 plain-text format."""
        lines = ["QGC WPL 110"]
        if home_lat is None or home_lon is None:
            if self.home is not None:
                home_lat, home_lon, home_alt = self.home
            elif self.items:
                home_lat = self.items[0].latitude_deg
                home_lon = self.items[0].longitude_deg
                home_alt = 0.0
            else:
                home_lat, home_lon, home_alt = 0.0, 0.0, 0.0

        lines.append(
            f"0\t1\t0\t16\t0.0\t0.0\t0.0\t0.0\t{home_lat:.8f}\t{home_lon:.8f}\t{home_alt:.2f}\t1"
        )
        for seq, item in enumerate(self.items, start=1):
            if item.command is MissionCommand.DO_CHANGE_SPEED:
                spd = 0.0 if item.speed_mps is None else float(item.speed_mps)
                lines.append(
                    f"{seq}\t0\t3\t{int(item.command)}\t0.0\t{spd:.3f}\t-1.0\t0.0\t0.00000000\t0.00000000\t0.00\t1"
                )
            else:
                p1 = float(item.hold_time_s)
                p2 = 0.0 if item.accept_radius_m is None else float(item.accept_radius_m)
                p3 = 1.0 if item.switch_to_map_localization else 0.0
                p4 = "nan" if item.yaw_deg is None else f"{float(item.yaw_deg):.2f}"
                lines.append(
                    f"{seq}\t0\t3\t{int(item.command)}\t{p1:.2f}\t{p2:.2f}\t{p3:.1f}\t{p4}\t"
                    f"{item.latitude_deg:.8f}\t{item.longitude_deg:.8f}\t{item.altitude_m:.2f}\t1"
                )
        return "\n".join(lines) + "\n"

    @classmethod
    def from_qgc_wpl(cls, text: str) -> MissionPlan:
        """Parse QGC WPL 110 / 120 waypoint list text into a MissionPlan."""
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
        if not lines or not lines[0].startswith("QGC WPL"):
            raise ValueError("Invalid QGC WPL header (expected 'QGC WPL 110' or 'QGC WPL 120')")

        home: tuple[float, float, float] | None = None
        items: list[WaypointItem] = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 12:
                raise ValueError(f"Malformed WPL row: {line}")
            seq = int(parts[0])
            cmd_id = int(parts[3])
            p1 = float(parts[4])
            p2 = float(parts[5])
            p3 = float(parts[6])
            p4_raw = parts[7].lower()
            yaw_deg = None if p4_raw in {"nan", "none"} else float(p4_raw)
            lat = float(parts[8])
            lon = float(parts[9])
            alt = float(parts[10])

            if seq == 0:
                home = (lat, lon, alt)
                continue
            try:
                cmd = MissionCommand(cmd_id)
            except ValueError as exc:
                raise ValueError(f"Unsupported MAV_CMD in WPL: {cmd_id}") from exc

            if cmd is MissionCommand.DO_CHANGE_SPEED:
                items.append(
                    WaypointItem(
                        command=cmd,
                        latitude_deg=0.0,
                        longitude_deg=0.0,
                        altitude_m=0.0,
                        speed_mps=p2 if p2 > 0 else None,
                    )
                )
            else:
                handoff = cmd in {
                    MissionCommand.WAYPOINT,
                    MissionCommand.SPLINE_WAYPOINT,
                    MissionCommand.LOITER_TIME,
                } and p3 >= 0.5
                items.append(
                    WaypointItem(
                        command=cmd,
                        latitude_deg=lat,
                        longitude_deg=lon,
                        altitude_m=alt,
                        hold_time_s=max(0.0, p1),
                        accept_radius_m=p2 if p2 > 0.0 else None,
                        yaw_deg=yaw_deg if yaw_deg is None or math.isfinite(yaw_deg) else None,
                        switch_to_map_localization=handoff,
                    )
                )
        return cls(items=items, home=home)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "format": "ardupilot_anafi_mission_v1",
            "home": None if self.home is None else list(self.home),
            "items": [item.to_json_dict() for item in self.items],
            "inclusion_polygon": [list(pt) for pt in self.inclusion_polygon],
            "exclusion_polygons": [[list(pt) for pt in poly] for poly in self.exclusion_polygons],
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> MissionPlan:
        raw_home = data.get("home")
        home = (
            (float(raw_home[0]), float(raw_home[1]), float(raw_home[2]))
            if isinstance(raw_home, (list, tuple)) and len(raw_home) == 3
            else None
        )
        items = [WaypointItem.from_json_dict(entry) for entry in data.get("items", [])]
        inc = [(float(pt[0]), float(pt[1])) for pt in data.get("inclusion_polygon", [])]
        exc = [[(float(pt[0]), float(pt[1])) for pt in poly] for poly in data.get("exclusion_polygons", [])]
        return cls(items=items, home=home, inclusion_polygon=inc, exclusion_polygons=exc)


def generate_survey_grid(
    center_lat: float,
    center_lon: float,
    *,
    width_m: float,
    length_m: float,
    lane_spacing_m: float,
    altitude_m: float,
    heading_deg: float = 0.0,
    hold_time_s: float = 0.0,
    spline_turns: bool = False,
    add_rtl: bool = True,
) -> MissionPlan:
    """Generate a boustrophedon (lawn-mower) GPS survey mission around a center coordinate."""
    if width_m <= 0.0 or length_m <= 0.0 or lane_spacing_m <= 0.0:
        raise ValueError("Survey dimensions and spacing must be > 0")
    lanes = max(1, int(math.floor(width_m / lane_spacing_m)) + 1)
    half_w = width_m * 0.5
    half_l = length_m * 0.5
    theta = math.radians(heading_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cmd = MissionCommand.SPLINE_WAYPOINT if spline_turns else MissionCommand.WAYPOINT

    items: list[WaypointItem] = []
    for lane_idx in range(lanes):
        cross = -half_w if lanes == 1 else -half_w + (width_m * lane_idx / (lanes - 1))
        along_pair = (-half_l, half_l) if lane_idx % 2 == 0 else (half_l, -half_l)
        for end_idx, along in enumerate(along_pair):
            north_m = along * cos_t - cross * sin_t
            east_m = along * sin_t + cross * cos_t
            lat, lon, _ = ned_to_llh(center_lat, center_lon, 0.0, north_m, east_m, 0.0)
            items.append(
                WaypointItem(
                    command=cmd,
                    latitude_deg=lat,
                    longitude_deg=lon,
                    altitude_m=altitude_m,
                    hold_time_s=hold_time_s,
                    label=f"S{lane_idx + 1}-{end_idx + 1}",
                )
            )
    if add_rtl:
        items.append(
            WaypointItem(
                command=MissionCommand.RTL,
                latitude_deg=center_lat,
                longitude_deg=center_lon,
                altitude_m=altitude_m,
                label="RTL",
            )
        )
    return MissionPlan(items=items)


def sqrt_controller(
    error: float,
    p: float,
    second_ord_lim: float,
    dt: float = 0.0,
) -> float:
    """ArduPilot AC_PosControl::sqrt_controller piecewise linear + sqrt braking law."""
    if p <= 0.0:
        return 0.0
    if second_ord_lim <= 0.0:
        out = error * p
    else:
        linear_dist = second_ord_lim / (p * p)
        if abs(error) > linear_dist:
            out = math.copysign(
                math.sqrt(max(0.0, 2.0 * second_ord_lim * (abs(error) - linear_dist * 0.5))),
                error,
            )
        else:
            out = error * p
    if dt > 0.0:
        max_out = abs(error) / dt
        if abs(out) > max_out:
            out = math.copysign(max_out, out)
    return out


def calc_leash_length(speed_mps: float, accel_mps2: float, p: float) -> float:
    """ArduPilot AC_PosControl::calc_leash_length tracking leash bound."""
    p = max(0.05, float(p))
    speed = max(0.0, float(speed_mps))
    accel = max(0.05, float(accel_mps2))
    leash = max(speed / p, (speed * speed) / (2.0 * accel) + accel / (2.0 * p * p))
    return max(1.0, leash)


def calc_corner_speed(
    v_max: float,
    accel_max: float,
    wp_radius: float,
    dir_in_ne: tuple[float, float],
    dir_out_ne: tuple[float, float],
) -> float:
    """Compute safe cornering speed given incoming/outgoing horizontal directions."""
    in_norm = math.hypot(dir_in_ne[0], dir_in_ne[1])
    out_norm = math.hypot(dir_out_ne[0], dir_out_ne[1])
    if in_norm < 1e-6 or out_norm < 1e-6:
        return 0.0
    dot = (dir_in_ne[0] * dir_out_ne[0] + dir_in_ne[1] * dir_out_ne[1]) / (in_norm * out_norm)
    dot = max(-1.0, min(1.0, dot))
    turn_angle = math.acos(dot)
    if turn_angle >= math.pi * 0.5 - 1e-4:
        return 0.0
    if turn_angle <= 1e-3:
        return max(0.0, v_max)
    fillet_r = max(0.2, wp_radius) / math.tan(turn_angle * 0.5)
    v_corner = math.sqrt(max(0.0, accel_max * fillet_r))
    return max(0.0, min(v_max, v_corner))


def _stopping_distance(
    v: float,
    a: float,
    v_end: float,
    a_max: float,
    j_max: float,
) -> float:
    """Conservative jerk-limited braking distance from (v, a) down to (v_end, 0)."""
    if v <= v_end:
        return 0.0
    a_max = max(0.05, a_max)
    j_max = max(0.1, j_max)

    t1 = max(0.0, (a + a_max) / j_max)
    v1 = v + a * t1 - 0.5 * j_max * t1 * t1
    s1 = v * t1 + 0.5 * a * t1 * t1 - (1.0 / 6.0) * j_max * (t1 ** 3)

    t3 = a_max / j_max
    dv3 = -0.5 * a_max * t3
    if v1 + dv3 >= v_end:
        t2 = (v1 + dv3 - v_end) / a_max
        s2 = v1 * t2 - 0.5 * a_max * t2 * t2
        v_before_3 = v1 - a_max * t2
        s3 = v_before_3 * t3 - (1.0 / 3.0) * a_max * t3 * t3
        return max(0.0, s1 + s2 + s3)

    a_peak = -math.sqrt(max(0.0, 0.5 * a * a + j_max * (v - v_end)))
    t_down = max(0.0, (a - a_peak) / j_max)
    t_up = max(0.0, -a_peak / j_max)
    v_mid = v + a * t_down - 0.5 * j_max * t_down * t_down
    s_down = v * t_down + 0.5 * a * t_down * t_down - (1.0 / 6.0) * j_max * (t_down ** 3)
    s_up = v_mid * t_up + 0.5 * a_peak * t_up * t_up + (1.0 / 6.0) * j_max * (t_up ** 3)
    return max(0.0, s_down + s_up)


class SCurveProfile:
    """Jerk-limited 1D S-curve motion generator along a segment [0, length]."""

    def __init__(
        self,
        length_m: float,
        *,
        v_start: float = 0.0,
        v_max: float = 2.0,
        v_end: float = 0.0,
        a_max: float = 1.0,
        j_max: float = 2.0,
    ) -> None:
        self.length = max(0.0, float(length_m))
        self.v_max = max(0.1, float(v_max))
        self.v_end = max(0.0, min(self.v_max, float(v_end)))
        self.a_max = max(0.05, float(a_max))
        self.j_max = max(0.1, float(j_max))
        self.s = 0.0
        self.v = max(0.0, min(self.v_max, float(v_start)))
        self.a = 0.0
        self.finished = self.length <= 1e-4

    def _desired_substep_accel(self, remaining: float) -> float:
        stop_dist = _stopping_distance(self.v, self.a, self.v_end, self.a_max, self.j_max)
        if remaining <= stop_dist + 0.02 * max(0.5, self.v):
            if self.v <= self.v_end + 1e-3:
                return 0.0
            dv_end = max(0.0, self.v - self.v_end)
            flare_a = -math.sqrt(max(0.0, 2.0 * self.j_max * dv_end))
            needed_a = -(self.v * self.v - self.v_end * self.v_end) / max(0.05, 2.0 * remaining)
            return max(-self.a_max, min(0.0, max(flare_a, needed_a)))
        if self.v < self.v_max:
            dv = max(0.0, self.v_max - self.v)
            return min(self.a_max, math.sqrt(max(0.0, 2.0 * self.j_max * dv)))
        return 0.0

    def _integrate_substep(self, h: float) -> bool:
        remaining = self.length - self.s
        if remaining <= 1e-4:
            self.s = self.length
            self.v = self.v_end
            self.a = 0.0
            self.finished = True
            return False

        desired_a = self._desired_substep_accel(remaining)
        max_da = self.j_max * h
        da = max(-max_da, min(max_da, desired_a - self.a))
        next_a = max(-self.a_max, min(self.a_max, self.a + da))
        next_v = self.v + 0.5 * (self.a + next_a) * h
        if next_v < 0.0:
            next_v = 0.0
            next_a = max(-self.a_max, min(self.a_max, max(self.a - max_da, min(0.0, self.a + max_da))))
        elif next_v > self.v_max:
            next_v = self.v_max
            if next_a > 0.0:
                next_a = max(0.0, self.a - max_da)

        ds = 0.5 * (self.v + next_v) * h
        if self.s + ds >= self.length:
            self.s = self.length
            self.v = self.v_end
            self.a = 0.0
            self.finished = True
            return False
        self.s += ds
        self.v = next_v
        self.a = next_a
        return True

    def advance(self, dt: float, *, track_scale: float = 1.0) -> tuple[float, float, float]:
        """Advance S-curve state by dt * clamp(track_scale, 0, 1)."""
        if self.finished:
            return self.s, self.v, self.a
        dt_eff = max(0.0, float(dt)) * max(0.0, min(1.0, float(track_scale)))
        if dt_eff <= 0.0:
            return self.s, self.v, self.a

        substeps = max(1, int(math.ceil(dt_eff / 0.02)))
        h = dt_eff / substeps
        for _ in range(substeps):
            if not self._integrate_substep(h):
                break
        return self.s, self.v, self.a


class HermiteSpline3D:
    """Arc-length-parameterized cubic Hermite 3D spline for AP_Mission SPLINE_WAYPOINT."""

    def __init__(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        tangent0: tuple[float, float, float],
        tangent1: tuple[float, float, float],
        *,
        samples: int = 64,
    ) -> None:
        self.p0 = p0
        self.p1 = p1
        chord = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
        scale = max(0.5, 0.8 * chord)
        self.m0 = tuple(tangent0[i] * scale for i in range(3))
        self.m1 = tuple(tangent1[i] * scale for i in range(3))

        self._ts: list[float] = []
        self._pts: list[tuple[float, float, float]] = []
        self._cum_s: list[float] = []
        total_s = 0.0
        prev_pt = p0
        for idx in range(samples + 1):
            t = idx / samples
            pt = self._eval_raw(t)
            if idx > 0:
                total_s += math.sqrt(sum((pt[i] - prev_pt[i]) ** 2 for i in range(3)))
            self._ts.append(t)
            self._pts.append(pt)
            self._cum_s.append(total_s)
            prev_pt = pt
        self.length = total_s

    def _eval_raw(self, t: float) -> tuple[float, float, float]:
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        return (
            h00 * self.p0[0] + h10 * self.m0[0] + h01 * self.p1[0] + h11 * self.m1[0],
            h00 * self.p0[1] + h10 * self.m0[1] + h01 * self.p1[1] + h11 * self.m1[1],
            h00 * self.p0[2] + h10 * self.m0[2] + h01 * self.p1[2] + h11 * self.m1[2],
        )

    def _eval_deriv_raw(self, t: float) -> tuple[float, float, float]:
        t2 = t * t
        dh00 = 6.0 * t2 - 6.0 * t
        dh10 = 3.0 * t2 - 4.0 * t + 1.0
        dh01 = -6.0 * t2 + 6.0 * t
        dh11 = 3.0 * t2 - 2.0 * t
        return (
            dh00 * self.p0[0] + dh10 * self.m0[0] + dh01 * self.p1[0] + dh11 * self.m1[0],
            dh00 * self.p0[1] + dh10 * self.m0[1] + dh01 * self.p1[1] + dh11 * self.m1[1],
            dh00 * self.p0[2] + dh10 * self.m0[2] + dh01 * self.p1[2] + dh11 * self.m1[2],
        )

    def evaluate(self, s: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Evaluate (pos_ned, unit_tangent_ned) at arc-length s in [0, length]."""
        if self.length <= 1e-6:
            return self.p1, (1.0, 0.0, 0.0)
        s_clamped = max(0.0, min(self.length, float(s)))
        lo, hi = 0, len(self._cum_s) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._cum_s[mid] <= s_clamped:
                lo = mid
            else:
                hi = mid
        s0, s1 = self._cum_s[lo], self._cum_s[hi]
        frac = 0.0 if s1 <= s0 else (s_clamped - s0) / (s1 - s0)
        t = self._ts[lo] + frac * (self._ts[hi] - self._ts[lo])
        pos = self._eval_raw(t)
        deriv = self._eval_deriv_raw(t)
        dnorm = math.sqrt(sum(c * c for c in deriv))
        if dnorm <= 1e-6:
            tangent = (1.0, 0.0, 0.0)
        else:
            tangent = (deriv[0] / dnorm, deriv[1] / dnorm, deriv[2] / dnorm)
        return pos, tangent


@dataclass(frozen=True)
class NavOutput:
    """Normalized PCMD-ready control output and navigation diagnostics."""

    roll: float
    pitch: float
    yaw: float
    gaz: float
    target_ned: tuple[float, float, float]
    target_vel_ned: tuple[float, float, float]
    desired_yaw_rad: float
    active_wp_index: int
    total_wp_count: int
    distance_to_wp_m: float
    cross_track_error_m: float
    along_track_m: float
    track_length_m: float
    scurve_speed_mps: float
    phase: str
    status_text: str


class PositionController:
    """ArduPilot AC_PosControl cascaded position/velocity/yaw controller."""

    def __init__(self, params: NavParams) -> None:
        self.params = params
        self._vel_int_n = 0.0
        self._vel_int_e = 0.0

    def reset(self) -> None:
        self._vel_int_n = 0.0
        self._vel_int_e = 0.0

    def compute(
        self,
        pos_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        yaw_rad: float,
        target_ned: tuple[float, float, float],
        target_vel_ff_ned: tuple[float, float, float],
        desired_yaw_rad: float,
        dt: float,
        *,
        cruise_speed_mps: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute normalized (roll, pitch, yaw, gaz) in [-1.0, 1.0]."""
        p = self.params
        dt = max(1e-3, min(0.5, float(dt)))

        err_n = target_ned[0] - pos_ned[0]
        err_e = target_ned[1] - pos_ned[1]
        err_xy = math.hypot(err_n, err_e)
        if err_xy > 1e-6:
            v_corr_mag = sqrt_controller(err_xy, p.pos_xy_p, p.wpnav_accel_mps2, dt)
            v_corr_n = v_corr_mag * (err_n / err_xy)
            v_corr_e = v_corr_mag * (err_e / err_xy)
        else:
            v_corr_n = 0.0
            v_corr_e = 0.0

        des_vn = target_vel_ff_ned[0] + v_corr_n
        des_ve = target_vel_ff_ned[1] + v_corr_e
        speed_cap = max(
            p.wpnav_speed_mps if cruise_speed_mps is None else cruise_speed_mps,
            math.hypot(target_vel_ff_ned[0], target_vel_ff_ned[1]),
        ) + 0.5
        des_v_mag = math.hypot(des_vn, des_ve)
        if des_v_mag > speed_cap > 0.0:
            scale = speed_cap / des_v_mag
            des_vn *= scale
            des_ve *= scale

        verr_n = des_vn - vel_ned[0]
        verr_e = des_ve - vel_ned[1]
        self._vel_int_n += verr_n * p.vel_xy_i * dt
        self._vel_int_e += verr_e * p.vel_xy_i * dt
        int_mag = math.hypot(self._vel_int_n, self._vel_int_e)
        if int_mag > p.vel_xy_i_max > 0.0:
            iscale = p.vel_xy_i_max / int_mag
            self._vel_int_n *= iscale
            self._vel_int_e *= iscale

        cmd_vn = des_vn + p.vel_xy_p * verr_n + self._vel_int_n * p.max_speed_for_full_stick_mps
        cmd_ve = des_ve + p.vel_xy_p * verr_e + self._vel_int_e * p.max_speed_for_full_stick_mps

        v_right, v_forward = ned_to_body_horizontal(cmd_vn, cmd_ve, yaw_rad)
        full_xy = max(0.5, p.max_speed_for_full_stick_mps)
        roll = v_right / full_xy
        pitch = v_forward / full_xy
        horiz_norm = math.hypot(roll, pitch)
        if horiz_norm > 1.0:
            roll /= horiz_norm
            pitch /= horiz_norm

        err_up = (-target_ned[2]) - (-pos_ned[2])
        v_up_corr = sqrt_controller(err_up, p.pos_z_p, p.wpnav_accel_z_mps2, dt)
        des_v_up = (-target_vel_ff_ned[2]) + v_up_corr
        des_v_up = max(-p.wpnav_speed_dn_mps, min(p.wpnav_speed_up_mps, des_v_up))
        cur_v_up = -vel_ned[2]
        cmd_v_up = des_v_up + p.vel_z_p * (des_v_up - cur_v_up)
        gaz = max(-1.0, min(1.0, cmd_v_up / max(0.5, p.max_vspeed_for_full_stick_mps)))

        yaw_err = wrap_pi(desired_yaw_rad - yaw_rad)
        max_yaw_rad_s = math.radians(max(5.0, p.max_yaw_rate_dps))
        des_yaw_rate = sqrt_controller(yaw_err, p.yaw_p, max_yaw_rad_s * 1.5, dt)
        des_yaw_rate = max(-max_yaw_rad_s, min(max_yaw_rad_s, des_yaw_rate))
        yaw = max(-1.0, min(1.0, des_yaw_rate / max_yaw_rad_s))

        return (roll, pitch, yaw, gaz)


class WaypointNavigator:
    """ArduPilot AC_WPNav implementation with S-curve, Hermite spline, and RTL."""

    def __init__(
        self,
        plan: MissionPlan,
        home_lat: float,
        home_lon: float,
        home_alt: float,
        params: NavParams | None = None,
    ) -> None:
        self.plan = plan
        self.home = (float(home_lat), float(home_lon), float(home_alt))
        self.params = params or NavParams()
        self.pos_ctrl = PositionController(self.params)

        self._active_speed_mps = max(0.2, self.params.wpnav_speed_mps)
        self._wp_index = 0
        self._phase = "idle"
        self._hold_elapsed_s = 0.0
        self._holding = False

        self._seg_start_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._seg_end_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._seg_spline: HermiteSpline3D | None = None
        self._scurve: SCurveProfile | None = None
        self._target_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._target_vel_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._desired_yaw_rad = 0.0
        self._rtl_stage: str | None = None
        self._last_nav_dir_ne: tuple[float, float] | None = None
        self._prev_baro_alt_m: float | None = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def active_wp_index(self) -> int:
        return self._wp_index

    def _item_ned(self, item: WaypointItem) -> tuple[float, float, float]:
        if item.command is MissionCommand.RTL:
            return (0.0, 0.0, -max(self.params.fence_alt_min_m, self.params.rtl_alt_m))
        n, e, _ = llh_to_ned(
            self.home[0],
            self.home[1],
            self.home[2],
            item.latitude_deg,
            item.longitude_deg,
            self.home[2],
        )
        return (n, e, -float(item.altitude_m))

    def _fix_baro_alt(self, fix: GpsFix) -> float:
        baro = fix.effective_baro_altitude_m
        if baro is None or not math.isfinite(baro):
            raise ValueError("缺少氣壓計相對高度")
        return float(baro)

    def _fix_to_ned(self, fix: GpsFix) -> tuple[float, float, float]:
        if not fix.valid_coordinates or fix.latitude_deg is None or fix.longitude_deg is None:
            raise ValueError("Cannot convert invalid GpsFix to NED")
        n, e, _ = llh_to_ned(
            self.home[0],
            self.home[1],
            self.home[2],
            fix.latitude_deg,
            fix.longitude_deg,
            self.home[2],
        )
        return (n, e, -self._fix_baro_alt(fix))

    def start(self, fix: GpsFix) -> None:
        """Initialize navigation from the aircraft's current GPS fix."""
        errors = self.plan.validate(self.home[0], self.home[1], self.params)
        if errors:
            raise ValueError("; ".join(errors))
        self.pos_ctrl.reset()
        self._active_speed_mps = max(0.2, self.params.wpnav_speed_mps)
        self._wp_index = 0
        self._hold_elapsed_s = 0.0
        self._holding = False
        self._rtl_stage = None
        self._last_nav_dir_ne = None
        self._prev_baro_alt_m = self._fix_baro_alt(fix)

        cur_ned = self._fix_to_ned(fix)
        self._target_ned = cur_ned
        self._desired_yaw_rad = 0.0 if fix.yaw_rad is None else wrap_pi(fix.yaw_rad)
        self._phase = "flying"
        self._setup_next_executable_item(cur_ned)

    def _peek_next_nav_item(self, start_idx: int) -> WaypointItem | None:
        for idx in range(start_idx, len(self.plan.items)):
            item = self.plan.items[idx]
            if item.is_navigation:
                return item
        return None

    def _setup_next_executable_item(self, start_ned: tuple[float, float, float]) -> None:
        while self._wp_index < len(self.plan.items):
            item = self.plan.items[self._wp_index]
            if item.command is MissionCommand.DO_CHANGE_SPEED:
                if item.speed_mps is not None and item.speed_mps > 0.0:
                    self._active_speed_mps = float(item.speed_mps)
                self._wp_index += 1
                continue
            if item.command is MissionCommand.LAND:
                self._phase = "land_requested"
                self._scurve = None
                self._seg_spline = None
                self._target_ned = start_ned
                self._target_vel_ned = (0.0, 0.0, 0.0)
                return
            if item.command is MissionCommand.RTL:
                self._setup_rtl_climb(start_ned)
                return
            self._setup_segment_to_item(start_ned, item)
            return

        self._phase = "completed"
        self._scurve = None
        self._seg_spline = None
        self._target_vel_ned = (0.0, 0.0, 0.0)

    def _setup_rtl_climb(self, cur_ned: tuple[float, float, float]) -> None:
        self._phase = "rtl_climb"
        self._rtl_stage = "climb"
        self._holding = False
        target_alt = max(-cur_ned[2], self.params.rtl_alt_m)
        end_ned = (cur_ned[0], cur_ned[1], -target_alt)
        self._build_linear_segment(
            cur_ned, end_ned, v_start=0.0, v_end=0.0, speed=self.params.wpnav_speed_up_mps
        )

    def _setup_rtl_return(self, cur_ned: tuple[float, float, float]) -> None:
        self._phase = "rtl_return"
        self._rtl_stage = "return"
        self._holding = False
        target_alt = max(-cur_ned[2], self.params.rtl_alt_m)
        end_ned = (0.0, 0.0, -target_alt)
        self._build_linear_segment(
            cur_ned, end_ned, v_start=0.0, v_end=0.0, speed=self._active_speed_mps
        )

    def _setup_segment_to_item(
        self, start_ned: tuple[float, float, float], item: WaypointItem
    ) -> None:
        self._phase = "flying"
        self._holding = False
        self._hold_elapsed_s = 0.0
        end_ned = self._item_ned(item)

        d_ned = (end_ned[0] - start_ned[0], end_ned[1] - start_ned[1], end_ned[2] - start_ned[2])
        seg_len = math.sqrt(sum(c * c for c in d_ned))
        seg_dir_ne = (d_ned[0], d_ned[1])

        v_start = 0.0 if self._scurve is None else self._scurve.v
        v_end = 0.0
        if (
            not item.switch_to_map_localization
            and item.hold_time_s <= 0.0
            and item.command is not MissionCommand.LOITER_TIME
        ):
            nxt = self._peek_next_nav_item(self._wp_index + 1)
            if nxt is not None and nxt.command in {MissionCommand.WAYPOINT, MissionCommand.SPLINE_WAYPOINT}:
                nxt_ned = self._item_ned(nxt)
                out_ne = (nxt_ned[0] - end_ned[0], nxt_ned[1] - end_ned[1])
                acc_r = item.accept_radius_m or self.params.wpnav_radius_m
                v_end = calc_corner_speed(
                    self._active_speed_mps,
                    self.params.wpnav_accel_mps2,
                    acc_r,
                    seg_dir_ne,
                    out_ne,
                )

        if item.command is MissionCommand.SPLINE_WAYPOINT and seg_len > 0.2:
            t0 = self._tangent_at_start(start_ned, end_ned)
            t1 = self._tangent_at_end(start_ned, end_ned)
            spline = HermiteSpline3D(start_ned, end_ned, t0, t1)
            self._seg_start_ned = start_ned
            self._seg_end_ned = end_ned
            self._seg_spline = spline
            self._scurve = SCurveProfile(
                spline.length,
                v_start=v_start,
                v_max=self._active_speed_mps,
                v_end=v_end,
                a_max=self.params.wpnav_accel_mps2,
                j_max=self.params.wpnav_jerk_mps3,
            )
        else:
            self._build_linear_segment(
                start_ned,
                end_ned,
                v_start=v_start,
                v_end=v_end,
                speed=self._active_speed_mps,
            )
        if math.hypot(d_ned[0], d_ned[1]) > 0.1:
            self._last_nav_dir_ne = (d_ned[0], d_ned[1])

    def _unit_vec3(self, v: tuple[float, float, float]) -> tuple[float, float, float]:
        n = math.sqrt(sum(c * c for c in v))
        if n <= 1e-6:
            return (1.0, 0.0, 0.0)
        return (v[0] / n, v[1] / n, v[2] / n)

    def _tangent_at_start(
        self, start_ned: tuple[float, float, float], end_ned: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        chord = self._unit_vec3(
            (end_ned[0] - start_ned[0], end_ned[1] - start_ned[1], end_ned[2] - start_ned[2])
        )
        if self._last_nav_dir_ne is not None:
            prev_u = self._unit_vec3((self._last_nav_dir_ne[0], self._last_nav_dir_ne[1], 0.0))
            return self._unit_vec3((prev_u[0] + chord[0], prev_u[1] + chord[1], chord[2]))
        return chord

    def _tangent_at_end(
        self, start_ned: tuple[float, float, float], end_ned: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        in_v = self._unit_vec3(
            (end_ned[0] - start_ned[0], end_ned[1] - start_ned[1], end_ned[2] - start_ned[2])
        )
        nxt = self._peek_next_nav_item(self._wp_index + 1)
        if nxt is not None and nxt.command in {MissionCommand.WAYPOINT, MissionCommand.SPLINE_WAYPOINT}:
            nxt_ned = self._item_ned(nxt)
            out_v = self._unit_vec3(
                (nxt_ned[0] - end_ned[0], nxt_ned[1] - end_ned[1], nxt_ned[2] - end_ned[2])
            )
            return self._unit_vec3((in_v[0] + out_v[0], in_v[1] + out_v[1], in_v[2] + out_v[2]))
        return in_v

    def _build_linear_segment(
        self,
        start_ned: tuple[float, float, float],
        end_ned: tuple[float, float, float],
        *,
        v_start: float,
        v_end: float,
        speed: float,
    ) -> None:
        self._seg_start_ned = start_ned
        self._seg_end_ned = end_ned
        self._seg_spline = None
        length = math.sqrt(sum((end_ned[i] - start_ned[i]) ** 2 for i in range(3)))
        self._scurve = SCurveProfile(
            length,
            v_start=v_start,
            v_max=max(0.1, speed),
            v_end=v_end,
            a_max=self.params.wpnav_accel_mps2,
            j_max=self.params.wpnav_jerk_mps3,
        )

    def _eval_segment(self, s: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if self._seg_spline is not None:
            return self._seg_spline.evaluate(s)
        total = self._scurve.length if self._scurve is not None else 0.0
        if total <= 1e-6:
            return self._seg_end_ned, (0.0, 0.0, 0.0)
        frac = max(0.0, min(1.0, s / total))
        dx = self._seg_end_ned[0] - self._seg_start_ned[0]
        dy = self._seg_end_ned[1] - self._seg_start_ned[1]
        dz = self._seg_end_ned[2] - self._seg_start_ned[2]
        pos = (
            self._seg_start_ned[0] + frac * dx,
            self._seg_start_ned[1] + frac * dy,
            self._seg_start_ned[2] + frac * dz,
        )
        tangent = (dx / total, dy / total, dz / total)
        return pos, tangent

    def _cross_track_error_m(self, cur_ned: tuple[float, float, float]) -> float:
        if self._seg_spline is not None:
            return math.hypot(cur_ned[0] - self._target_ned[0], cur_ned[1] - self._target_ned[1])
        ax, ay = self._seg_start_ned[0], self._seg_start_ned[1]
        bx, by = self._seg_end_ned[0], self._seg_end_ned[1]
        abx, aby = bx - ax, by - ay
        ab_len = math.hypot(abx, aby)
        if ab_len <= 1e-4:
            return math.hypot(cur_ned[0] - bx, cur_ned[1] - by)
        apx, apy = cur_ned[0] - ax, cur_ned[1] - ay
        return abs(abx * apy - aby * apx) / ab_len

    def _update_desired_yaw(
        self,
        item: WaypointItem | None,
        cur_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        tangent: tuple[float, float, float],
    ) -> None:
        if item is not None and item.yaw_deg is not None and math.isfinite(item.yaw_deg):
            self._desired_yaw_rad = wrap_pi(math.radians(item.yaw_deg))
            return
        behavior = self.params.wp_yaw_behavior
        if behavior is YawBehavior.NEVER_CHANGE:
            return
        if behavior is YawBehavior.FACE_NEXT_WP_EXCEPT_RTL and self._phase in {"rtl_climb", "rtl_return"}:
            return
        if behavior is YawBehavior.FACE_ALONG_GPS_COURSE:
            if math.hypot(vel_ned[0], vel_ned[1]) > 0.4:
                self._desired_yaw_rad = wrap_pi(math.atan2(vel_ned[1], vel_ned[0]))
            elif math.hypot(tangent[0], tangent[1]) > 0.1:
                self._desired_yaw_rad = wrap_pi(math.atan2(tangent[1], tangent[0]))
            return
        dn = self._seg_end_ned[0] - cur_ned[0]
        de = self._seg_end_ned[1] - cur_ned[1]
        if math.hypot(dn, de) > max(1.0, self.params.wpnav_radius_m * 0.75):
            self._desired_yaw_rad = wrap_pi(math.atan2(de, dn))

    def advance_wp_target_along_track(
        self,
        cur_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        dt: float,
    ) -> tuple[float, float, float]:
        """Advance virtual target along track with ArduPilot leash protection."""
        item = self.plan.items[self._wp_index] if self._wp_index < len(self.plan.items) else None
        if self._scurve is None:
            self._target_vel_ned = (0.0, 0.0, 0.0)
            return self._target_ned

        lag_xy = math.hypot(self._target_ned[0] - cur_ned[0], self._target_ned[1] - cur_ned[1])
        leash_xy = calc_leash_length(
            self._active_speed_mps, self.params.wpnav_accel_mps2, self.params.pos_xy_p
        )
        track_scale = max(0.0, min(1.0, 1.0 - max(0.0, lag_xy - 0.5) / leash_xy))

        s, v_along, _ = self._scurve.advance(dt, track_scale=track_scale)
        pos, tangent = self._eval_segment(s)
        self._target_ned = pos
        self._target_vel_ned = (
            tangent[0] * v_along,
            tangent[1] * v_along,
            tangent[2] * v_along,
        )
        self._update_desired_yaw(item, cur_ned, vel_ned, tangent)
        return pos

    def _enter_map_localization_handoff(self, hold_ned: tuple[float, float, float]) -> None:
        self._phase = "handoff_map_localization"
        self._holding = False
        self._scurve = None
        self._seg_spline = None
        self._target_ned = hold_ned
        self._target_vel_ned = (0.0, 0.0, 0.0)

    def _vertical_vel_down_mps(self, fix: GpsFix, baro_alt_m: float, dt: float) -> float:
        if fix.vel_d_mps is not None and math.isfinite(fix.vel_d_mps):
            self._prev_baro_alt_m = baro_alt_m
            return float(fix.vel_d_mps)
        prev = self._prev_baro_alt_m
        self._prev_baro_alt_m = baro_alt_m
        if prev is None:
            return 0.0
        return max(-10.0, min(10.0, -(baro_alt_m - prev) / dt))

    def _handle_waypoint_arrival(self, item: WaypointItem, cur_ned: tuple[float, float, float]) -> None:
        if self._phase == "rtl_climb":
            self._setup_rtl_return(cur_ned)
        elif self._phase == "rtl_return":
            self._wp_index += 1
            self._setup_next_executable_item(self._seg_end_ned)
        elif item.hold_time_s > 0.0:
            self._phase = "holding"
            self._holding = True
            self._hold_elapsed_s = 0.0
            self._target_ned = self._seg_end_ned
            self._target_vel_ned = (0.0, 0.0, 0.0)
        elif item.switch_to_map_localization:
            self._enter_map_localization_handoff(self._seg_end_ned)
        else:
            self._wp_index += 1
            self._setup_next_executable_item(self._target_ned)

    def _advance_or_transition_waypoint(
        self,
        item: WaypointItem,
        accept_r: float,
        cur_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        dt: float,
    ) -> None:
        if self._holding:
            self._hold_elapsed_s += dt
            self._target_ned = self._seg_end_ned
            self._target_vel_ned = (0.0, 0.0, 0.0)
            if self._hold_elapsed_s >= max(0.0, item.hold_time_s):
                self._holding = False
                if item.switch_to_map_localization:
                    self._enter_map_localization_handoff(self._seg_end_ned)
                else:
                    self._wp_index += 1
                    self._setup_next_executable_item(self._target_ned)
            return
        self.advance_wp_target_along_track(cur_ned, vel_ned, dt)
        dist_xy = math.hypot(self._seg_end_ned[0] - cur_ned[0], self._seg_end_ned[1] - cur_ned[1])
        dist_z = abs(self._seg_end_ned[2] - cur_ned[2])
        scurve_done = self._scurve is None or self._scurve.finished
        continuous_corner = (
            self._scurve is not None
            and self._scurve.v_end > 0.2
            and self._scurve.s >= self._scurve.length * 0.75
        )
        if (
            dist_xy <= accept_r
            and dist_z <= self.params.wp_alt_tolerance_m
            and (scurve_done or continuous_corner)
        ):
            self._handle_waypoint_arrival(item, cur_ned)

    def step(self, fix: GpsFix, dt: float) -> NavOutput:
        """Run one AC_WPNav + AC_PosControl update tick."""
        dt = max(1e-3, min(0.5, float(dt)))
        baro_alt_m = self._fix_baro_alt(fix)
        cur_ned = self._fix_to_ned(fix)
        vel_ned = (
            0.0 if fix.vel_n_mps is None else float(fix.vel_n_mps),
            0.0 if fix.vel_e_mps is None else float(fix.vel_e_mps),
            self._vertical_vel_down_mps(fix, baro_alt_m, dt),
        )
        yaw_rad = self._desired_yaw_rad if fix.yaw_rad is None else float(fix.yaw_rad)

        total_wp = len(self.plan.items)
        if self._phase in {"idle", "completed", "land_requested", "handoff_map_localization"}:
            roll, pitch, yaw, gaz = self.pos_ctrl.compute(
                cur_ned,
                vel_ned,
                yaw_rad,
                self._target_ned,
                (0.0, 0.0, 0.0),
                self._desired_yaw_rad,
                dt,
                cruise_speed_mps=0.5,
            )
            return NavOutput(
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                gaz=gaz,
                target_ned=self._target_ned,
                target_vel_ned=(0.0, 0.0, 0.0),
                desired_yaw_rad=self._desired_yaw_rad,
                active_wp_index=min(self._wp_index + 1, total_wp)
                if self._phase == "handoff_map_localization"
                else min(self._wp_index, total_wp),
                total_wp_count=total_wp,
                distance_to_wp_m=0.0,
                cross_track_error_m=0.0,
                along_track_m=0.0,
                track_length_m=0.0,
                scurve_speed_mps=0.0,
                phase=self._phase,
                status_text=f"狀態：{self._phase}",
            )

        item = self.plan.items[self._wp_index]
        accept_r = item.accept_radius_m if item.accept_radius_m is not None else self.params.wpnav_radius_m
        self._advance_or_transition_waypoint(item, accept_r, cur_ned, vel_ned, dt)

        roll, pitch, yaw, gaz = self.pos_ctrl.compute(
            cur_ned,
            vel_ned,
            yaw_rad,
            self._target_ned,
            self._target_vel_ned,
            self._desired_yaw_rad,
            dt,
            cruise_speed_mps=self._active_speed_mps,
        )
        dist_3d = math.sqrt(sum((self._seg_end_ned[i] - cur_ned[i]) ** 2 for i in range(3)))
        s_now = 0.0 if self._scurve is None else self._scurve.s
        s_len = 0.0 if self._scurve is None else self._scurve.length
        v_now = 0.0 if self._scurve is None else self._scurve.v
        xtrack = self._cross_track_error_m(cur_ned)

        return NavOutput(
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            gaz=gaz,
            target_ned=self._target_ned,
            target_vel_ned=self._target_vel_ned,
            desired_yaw_rad=self._desired_yaw_rad,
            active_wp_index=(
                min(self._wp_index + 1, total_wp)
                if self._phase not in {"completed", "idle"}
                else total_wp
            ),
            total_wp_count=total_wp,
            distance_to_wp_m=dist_3d,
            cross_track_error_m=xtrack,
            along_track_m=s_now,
            track_length_m=s_len,
            scurve_speed_mps=v_now,
            phase=self._phase,
            status_text=(
                f"{self._phase} | WP {min(self._wp_index + 1, total_wp)}/{total_wp} | "
                f"距航點 {dist_3d:.1f}m | 偏航 {xtrack:.2f}m | 速度 {v_now:.1f}m/s"
            ),
        )

    def sample_preview_path_ned(self, points_per_spline: int = 24) -> list[tuple[float, float, float]]:
        """Sample the planned route (including spline curves) in local NED meters."""
        pts: list[tuple[float, float, float]] = [(0.0, 0.0, -self.params.fence_alt_min_m)]
        if self.plan.items:
            first_nav = next((it for it in self.plan.items if it.is_navigation), None)
            if first_nav is not None:
                alt = (
                    self.params.rtl_alt_m
                    if first_nav.command is MissionCommand.RTL
                    else first_nav.altitude_m
                )
                pts = [(0.0, 0.0, -float(alt))]
        last_dir_ne: tuple[float, float] | None = None
        nav_items = [it for it in self.plan.items if it.is_navigation]
        for idx, item in enumerate(nav_items):
            start = pts[-1]
            end = self._item_ned(item)
            if item.command is MissionCommand.RTL:
                climb = (start[0], start[1], -max(-start[2], self.params.rtl_alt_m))
                if abs(climb[2] - start[2]) > 0.2:
                    pts.append(climb)
                pts.append((0.0, 0.0, climb[2]))
                last_dir_ne = (-start[0], -start[1])
                continue
            if item.command is MissionCommand.SPLINE_WAYPOINT:
                chord = self._unit_vec3((end[0] - start[0], end[1] - start[1], end[2] - start[2]))
                t0 = (
                    self._unit_vec3((last_dir_ne[0], last_dir_ne[1], 0.0))
                    if last_dir_ne is not None
                    else chord
                )
                t0 = self._unit_vec3((t0[0] + chord[0], t0[1] + chord[1], chord[2]))
                if idx + 1 < len(nav_items) and nav_items[idx + 1].command in {
                    MissionCommand.WAYPOINT,
                    MissionCommand.SPLINE_WAYPOINT,
                }:
                    nxt_ned = self._item_ned(nav_items[idx + 1])
                    out_v = self._unit_vec3(
                        (nxt_ned[0] - end[0], nxt_ned[1] - end[1], nxt_ned[2] - end[2])
                    )
                    t1 = self._unit_vec3((chord[0] + out_v[0], chord[1] + out_v[1], chord[2] + out_v[2]))
                else:
                    t1 = chord
                spline = HermiteSpline3D(start, end, t0, t1, samples=points_per_spline)
                for step_i in range(1, points_per_spline + 1):
                    p, _ = spline.evaluate(spline.length * step_i / points_per_spline)
                    pts.append(p)
            else:
                pts.append(end)
            if math.hypot(end[0] - start[0], end[1] - start[1]) > 0.1:
                last_dir_ne = (end[0] - start[0], end[1] - start[1])
        return pts
