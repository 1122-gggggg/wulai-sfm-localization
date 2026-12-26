"""Real-time Parrot ANAFI GPS telemetry extraction, WGS84/NED geodesy, and track logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
ANAFI_GPS_SENTINEL = 500.0


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _finite_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _valid_lat_lon(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return False
    # Parrot ANAFI reports 500.0 before GPS fix and (0.0, 0.0) when uninitialized.
    if abs(lat - ANAFI_GPS_SENTINEL) < 1e-6 or abs(lon - ANAFI_GPS_SENTINEL) < 1e-6:
        return False
    if abs(lat) < 1e-9 and abs(lon) < 1e-9:
        return False
    return True


def wrap_pi(rad: float) -> float:
    """Wrap an angle in radians into [-pi, pi)."""
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_360(deg: float) -> float:
    """Wrap an angle in degrees into [0, 360)."""
    return float(deg) % 360.0


@dataclass(frozen=True)
class GpsFix:
    """Normalized snapshot of Parrot ANAFI GPS and inertial telemetry."""

    latitude_deg: float | None = None
    longitude_deg: float | None = None
    altitude_amsl_m: float | None = None
    rel_altitude_m: float | None = None
    baro_altitude_m: float | None = None
    baro_age_s: float | None = None
    agl_altitude_m: float | None = None
    lat_accuracy_m: float | None = None
    lon_accuracy_m: float | None = None
    alt_accuracy_m: float | None = None
    satellites: int | None = None
    fixed: bool | None = None
    yaw_rad: float | None = None
    vel_n_mps: float | None = None
    vel_e_mps: float | None = None
    vel_d_mps: float | None = None
    stamp_mono_s: float | None = None
    telemetry_age_s: float | None = None

    @property
    def valid_coordinates(self) -> bool:
        return _valid_lat_lon(self.latitude_deg, self.longitude_deg)

    @property
    def has_fix(self) -> bool:
        return self.fixed is True and self.valid_coordinates

    @property
    def horizontal_accuracy_m(self) -> float | None:
        lat_acc = self.lat_accuracy_m
        lon_acc = self.lon_accuracy_m
        if lat_acc is not None and lon_acc is not None:
            return math.hypot(lat_acc, lon_acc)
        return lat_acc if lat_acc is not None else lon_acc

    @property
    def effective_baro_altitude_m(self) -> float | None:
        return self.baro_altitude_m if self.baro_altitude_m is not None else self.rel_altitude_m

    @property
    def ground_speed_mps(self) -> float | None:
        if self.vel_n_mps is not None and self.vel_e_mps is not None:
            return math.hypot(self.vel_n_mps, self.vel_e_mps)
        return None


def _non_negative_float(value: Any) -> float | None:
    parsed = _finite_float(value)
    return None if parsed is None or parsed < 0.0 else parsed


def read_gps_fix(state: Any, now_mono_s: float | None = None) -> GpsFix:
    """Extract and sanitize real-time GPS telemetry from a DroneState-like object."""
    lat = _finite_float(getattr(state, "gps_latitude_deg", None))
    lon = _finite_float(getattr(state, "gps_longitude_deg", None))
    if not _valid_lat_lon(lat, lon):
        lat = None
        lon = None

    alt_amsl = _finite_float(getattr(state, "gps_altitude_m", None))
    if alt_amsl is not None and abs(alt_amsl - ANAFI_GPS_SENTINEL) < 1e-6 and lat is None:
        alt_amsl = None

    drone_alt = _finite_float(getattr(state, "drone_altitude_m", None))
    alt_ns = _finite_int(getattr(state, "altitude_mono_ns", None))
    mode_str = str(getattr(state, "mode", "") or "").upper()
    if drone_alt is not None:
        baro_alt = drone_alt
    elif alt_ns is not None or mode_str != "LIVE":
        baro_alt = _finite_float(getattr(state, "altitude_m", None))
    else:
        baro_alt = None

    sats = _finite_int(getattr(state, "gps_satellites", None))
    if sats is not None and sats < 0:
        sats = None

    raw_fixed = getattr(state, "gps_fixed", None)
    fixed = raw_fixed if isinstance(raw_fixed, bool) else None

    gps_ns = _finite_int(getattr(state, "gps_read_mono_ns", None))
    tel_ns = _finite_int(getattr(state, "telemetry_read_mono_ns", None))
    stamp_ns = gps_ns if gps_ns is not None else tel_ns
    stamp_s = None if stamp_ns is None else stamp_ns * 1e-9
    baro_stamp_ns = alt_ns if alt_ns is not None else tel_ns
    baro_stamp_s = None if baro_stamp_ns is None else baro_stamp_ns * 1e-9

    if now_mono_s is None:
        now_mono_s = time.monotonic()
    age_s = None if stamp_s is None else max(0.0, float(now_mono_s) - stamp_s)
    baro_age_s = None if baro_stamp_s is None else max(0.0, float(now_mono_s) - baro_stamp_s)

    return GpsFix(
        latitude_deg=lat,
        longitude_deg=lon,
        altitude_amsl_m=alt_amsl,
        rel_altitude_m=baro_alt,
        baro_altitude_m=baro_alt,
        baro_age_s=baro_age_s,
        agl_altitude_m=_non_negative_float(getattr(state, "agl_altitude_m", None)),
        lat_accuracy_m=_non_negative_float(getattr(state, "gps_latitude_accuracy_m", None)),
        lon_accuracy_m=_non_negative_float(getattr(state, "gps_longitude_accuracy_m", None)),
        alt_accuracy_m=_non_negative_float(getattr(state, "gps_altitude_accuracy_m", None)),
        satellites=sats,
        fixed=fixed,
        yaw_rad=_finite_float(getattr(state, "att_yaw", None)),
        vel_n_mps=_finite_float(getattr(state, "speed_north_mps", None)),
        vel_e_mps=_finite_float(getattr(state, "speed_east_mps", None)),
        vel_d_mps=_finite_float(getattr(state, "speed_down_mps", None)),
        stamp_mono_s=stamp_s,
        telemetry_age_s=age_s,
    )


def _earth_radii_m(lat_rad: float) -> tuple[float, float]:
    sin_lat = math.sin(lat_rad)
    denom = 1.0 - WGS84_E2 * sin_lat * sin_lat
    sqrt_denom = math.sqrt(denom)
    r_n = WGS84_A * (1.0 - WGS84_E2) / (denom * sqrt_denom)
    r_e = WGS84_A / sqrt_denom
    return r_n, r_e


def llh_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> tuple[float, float, float]:
    """Convert WGS84 geodetic coordinates to ECEF meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_val = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n_val + alt_m) * cos_lat * math.cos(lon)
    y = (n_val + alt_m) * cos_lat * math.sin(lon)
    z = (n_val * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return (x, y, z)


def llh_to_ned(
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
    lat: float,
    lon: float,
    alt: float,
) -> tuple[float, float, float]:
    """Convert WGS84 geodetic coordinates into local tangent-plane NED meters."""
    lat0_rad = math.radians(origin_lat)
    r_n, r_e = _earth_radii_m(lat0_rad)
    dlat_rad = math.radians(lat - origin_lat)
    dlon_rad = math.radians(lon - origin_lon)
    if dlon_rad > math.pi:
        dlon_rad -= 2.0 * math.pi
    elif dlon_rad < -math.pi:
        dlon_rad += 2.0 * math.pi
    north_m = dlat_rad * r_n
    east_m = dlon_rad * r_e * math.cos(lat0_rad)
    down_m = -(alt - origin_alt)
    return (north_m, east_m, down_m)


def ned_to_llh(
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
    north_m: float,
    east_m: float,
    down_m: float,
) -> tuple[float, float, float]:
    """Convert local tangent-plane NED meters back to WGS84 (lat, lon, alt)."""
    lat0_rad = math.radians(origin_lat)
    cos_lat0 = max(1e-9, abs(math.cos(lat0_rad)))
    r_n, r_e = _earth_radii_m(lat0_rad)
    lat = origin_lat + math.degrees(north_m / r_n)
    lon = origin_lon + math.degrees(east_m / (r_e * cos_lat0))
    lon = ((lon + 180.0) % 360.0) - 180.0
    alt = origin_alt - down_m
    return (lat, lon, alt)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle horizontal distance in meters on the WGS84 mean sphere."""
    r_mean = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda * 0.5) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return r_mean * c


def bearing_rad(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial forward azimuth in [0, 2*pi) clockwise from True North."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return math.atan2(y, x) % (2.0 * math.pi)


def ned_to_body_horizontal(v_n: float, v_e: float, yaw_rad: float) -> tuple[float, float]:
    """Rotate NED horizontal vector into ANAFI body frame (right, forward).

    ANAFI ``att_yaw`` uses 0 rad = North and +pi/2 rad = East.
    """
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    v_forward = v_n * c + v_e * s
    v_right = -v_n * s + v_e * c
    return (v_right, v_forward)


class GpsTrackRecorder:
    """Thread-safe CSV / JSONL logger for real-time ANAFI GPS tracks."""

    _CSV_FIELDS = (
        "wall_time_s",
        "mono_s",
        "fixed",
        "satellites",
        "latitude_deg",
        "longitude_deg",
        "altitude_amsl_m",
        "rel_altitude_m",
        "baro_altitude_m",
        "agl_altitude_m",
        "lat_accuracy_m",
        "lon_accuracy_m",
        "alt_accuracy_m",
        "yaw_deg",
        "vel_n_mps",
        "vel_e_mps",
        "vel_d_mps",
        "ground_speed_mps",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._csv_file: Any = None
        self._csv_writer: csv.DictWriter | None = None
        self._jsonl_file: Any = None
        self._csv_path: Path | None = None
        self._jsonl_path: Path | None = None
        self._count = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._csv_file is not None or self._jsonl_file is not None

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    @property
    def csv_path(self) -> Path | None:
        with self._lock:
            return self._csv_path

    def start(
        self,
        *,
        csv_path: Path | str | None = None,
        jsonl_path: Path | str | None = None,
    ) -> None:
        if csv_path is None and jsonl_path is None:
            raise ValueError("At least one of csv_path or jsonl_path is required")
        self.stop()
        with self._lock:
            self._count = 0
            if csv_path is not None:
                cpath = Path(csv_path)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                self._csv_file = cpath.open("w", encoding="utf-8", newline="")
                self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._CSV_FIELDS)
                self._csv_writer.writeheader()
                self._csv_file.flush()
                self._csv_path = cpath
            if jsonl_path is not None:
                jpath = Path(jsonl_path)
                jpath.parent.mkdir(parents=True, exist_ok=True)
                self._jsonl_file = jpath.open("w", encoding="utf-8")
                self._jsonl_path = jpath

    def record(self, fix: GpsFix, extra: dict[str, Any] | None = None) -> None:
        row: dict[str, Any] = {
            "wall_time_s": round(time.time(), 6),
            "mono_s": None if fix.stamp_mono_s is None else round(fix.stamp_mono_s, 6),
            "fixed": fix.fixed,
            "satellites": fix.satellites,
            "latitude_deg": fix.latitude_deg,
            "longitude_deg": fix.longitude_deg,
            "altitude_amsl_m": fix.altitude_amsl_m,
            "rel_altitude_m": fix.rel_altitude_m,
            "baro_altitude_m": fix.effective_baro_altitude_m,
            "agl_altitude_m": fix.agl_altitude_m,
            "lat_accuracy_m": fix.lat_accuracy_m,
            "lon_accuracy_m": fix.lon_accuracy_m,
            "alt_accuracy_m": fix.alt_accuracy_m,
            "yaw_deg": None if fix.yaw_rad is None else round(wrap_360(math.degrees(fix.yaw_rad)), 2),
            "vel_n_mps": fix.vel_n_mps,
            "vel_e_mps": fix.vel_e_mps,
            "vel_d_mps": fix.vel_d_mps,
            "ground_speed_mps": fix.ground_speed_mps,
        }
        with self._lock:
            if self._csv_writer is not None and self._csv_file is not None:
                self._csv_writer.writerow(row)
                self._csv_file.flush()
            if self._jsonl_file is not None:
                payload = dict(row)
                if extra:
                    payload.update(extra)
                self._jsonl_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._jsonl_file.flush()
            if self._csv_file is not None or self._jsonl_file is not None:
                self._count += 1

    def stop(self) -> None:
        with self._lock:
            if self._csv_file is not None:
                try:
                    self._csv_file.close()
                finally:
                    self._csv_file = None
                    self._csv_writer = None
                    self._csv_path = None
            if self._jsonl_file is not None:
                try:
                    self._jsonl_file.close()
                finally:
                    self._jsonl_file = None
                    self._jsonl_path = None
