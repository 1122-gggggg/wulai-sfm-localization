#!/usr/bin/env python3
"""Read-only CLI utility to stream real-time GPS telemetry from Parrot ANAFI."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OPERATOR_DIR = ROOT / "控制介面程式" / "operator_interface"
if str(OPERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(OPERATOR_DIR))

from gps_telemetry import (  # noqa: E402
    ANAFI_GPS_SENTINEL,
    GpsFix,
    GpsTrackRecorder,
    ned_to_llh,
    wrap_360,
)


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _non_negative(val: Any) -> float | None:
    parsed = _finite(val)
    return None if parsed is None or parsed < 0.0 else parsed


def _valid_coords(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return False
    if abs(lat - ANAFI_GPS_SENTINEL) < 1e-6 or abs(lon - ANAFI_GPS_SENTINEL) < 1e-6:
        return False
    if abs(lat) < 1e-9 and abs(lon) < 1e-9:
        return False
    return True


def _read_olympe_fix(drone: Any) -> GpsFix:
    from olympe.messages.ardrone3.GPSState import NumberOfSatelliteChanged
    from olympe.messages.ardrone3.GPSSettingsState import GPSFixStateChanged
    from olympe.messages.ardrone3.PilotingState import (
        AltitudeChanged,
        AttitudeChanged,
        GpsLocationChanged,
        SpeedChanged,
    )

    def state_of(msg_cls: Any) -> dict[str, Any]:
        try:
            if drone.check_state(msg_cls):
                val = drone.get_state(msg_cls)
                return dict(val) if val else {}
        except Exception:
            pass
        return {}

    gps_fix = state_of(GPSFixStateChanged)
    sats_msg = state_of(NumberOfSatelliteChanged)
    loc = state_of(GpsLocationChanged)
    alt = state_of(AltitudeChanged)
    att = state_of(AttitudeChanged)
    spd = state_of(SpeedChanged)

    fixed_raw = gps_fix.get("fixed")
    fixed = None if fixed_raw is None else (int(fixed_raw) == 1)
    sats_raw = sats_msg.get("numberOfSatellite")
    sats = None if sats_raw is None else max(0, int(sats_raw))

    lat = _finite(loc.get("latitude"))
    lon = _finite(loc.get("longitude"))
    if not _valid_coords(lat, lon):
        lat = None
        lon = None

    alt_amsl = _finite(loc.get("altitude"))
    if alt_amsl is not None and abs(alt_amsl - ANAFI_GPS_SENTINEL) < 1e-6 and lat is None:
        alt_amsl = None

    return GpsFix(
        latitude_deg=lat,
        longitude_deg=lon,
        altitude_amsl_m=alt_amsl,
        rel_altitude_m=_finite(alt.get("altitude")),
        agl_altitude_m=None,
        lat_accuracy_m=_non_negative(loc.get("latitude_accuracy")),
        lon_accuracy_m=_non_negative(loc.get("longitude_accuracy")),
        alt_accuracy_m=_non_negative(loc.get("altitude_accuracy")),
        satellites=sats,
        fixed=fixed,
        yaw_rad=_finite(att.get("yaw")),
        vel_n_mps=_finite(spd.get("speedX")),
        vel_e_mps=_finite(spd.get("speedY")),
        vel_d_mps=_finite(spd.get("speedZ")),
        stamp_mono_s=time.monotonic(),
        telemetry_age_s=0.0,
    )


def _sim_fix(step: int, hz: float) -> GpsFix:
    origin_lat, origin_lon, origin_alt = 22.627300, 120.301400, 2.0
    radius_m = 18.0
    omega = 0.25
    t = step / max(0.5, hz)
    theta = omega * t
    north_m = radius_m * math.cos(theta)
    east_m = radius_m * math.sin(theta)
    rel_alt_m = 12.0 + 1.0 * math.sin(0.5 * theta)
    lat, lon, amsl = ned_to_llh(origin_lat, origin_lon, origin_alt, north_m, east_m, -rel_alt_m)
    vel_n = -radius_m * omega * math.sin(theta)
    vel_e = radius_m * omega * math.cos(theta)
    yaw_rad = math.atan2(vel_e, vel_n)
    return GpsFix(
        latitude_deg=lat,
        longitude_deg=lon,
        altitude_amsl_m=amsl,
        rel_altitude_m=rel_alt_m,
        agl_altitude_m=rel_alt_m,
        lat_accuracy_m=1.1,
        lon_accuracy_m=1.1,
        alt_accuracy_m=1.5,
        satellites=14,
        fixed=True,
        yaw_rad=yaw_rad,
        vel_n_mps=vel_n,
        vel_e_mps=vel_e,
        vel_d_mps=0.0,
        stamp_mono_s=time.monotonic(),
        telemetry_age_s=0.0,
    )


def format_fix_line(fix: GpsFix) -> str:
    """Format one human-readable GPS telemetry status line."""
    ts = time.strftime("%H:%M:%S")
    fix_label = "FIX" if fix.has_fix else ("NO_FIX" if fix.fixed is False else "WAIT")
    sats = "--" if fix.satellites is None else f"{fix.satellites:02d}"
    lat_s = "---.------" if fix.latitude_deg is None else f"{fix.latitude_deg:+.6f}"
    lon_s = "----.------" if fix.longitude_deg is None else f"{fix.longitude_deg:+.6f}"
    rel_s = "--.-" if fix.rel_altitude_m is None else f"{fix.rel_altitude_m:5.1f}"
    amsl_s = "--.-" if fix.altitude_amsl_m is None else f"{fix.altitude_amsl_m:5.1f}"
    acc = fix.horizontal_accuracy_m
    acc_s = "--.-" if acc is None else f"{acc:4.1f}"
    spd = fix.ground_speed_mps
    spd_s = "--.-" if spd is None else f"{spd:4.1f}"
    hdg_s = "---" if fix.yaw_rad is None else f"{wrap_360(math.degrees(fix.yaw_rad)):03.0f}"
    return (
        f"[{ts}] {fix_label:<6} sats={sats} | "
        f"lat={lat_s} lon={lon_s} | "
        f"rel_alt={rel_s}m amsl={amsl_s}m | "
        f"acc=±{acc_s}m spd={spd_s}m/s hdg={hdg_s}°"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read real-time Parrot ANAFI GPS telemetry.")
    parser.add_argument(
        "--ip",
        default="192.168.53.1",
        help="ANAFI / SkyController 3 IP (192.168.53.1 SkyController, 192.168.42.1 direct Wi-Fi)",
    )
    parser.add_argument(
        "--hz", type=float, default=5.0, help="Polling frequency in Hz (default: 5.0)"
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--jsonl", type=Path, default=None, help="Optional JSONL output path")
    parser.add_argument("--sim", action="store_true", help="Run offline simulated GPS loop")
    parser.add_argument(
        "--count", type=int, default=0, help="Optional finite sample count (0 = infinite)"
    )
    args = parser.parse_args(argv)
    if args.hz <= 0.0:
        parser.error("--hz must be > 0")
    if args.count < 0:
        parser.error("--count must be >= 0")
    return args


def _run_reader_loop(
    args: argparse.Namespace,
    drone: Any,
    recorder: GpsTrackRecorder,
    is_running: Any,
) -> None:
    period_s = 1.0 / args.hz
    source = "sim" if args.sim else "anafi"
    samples = 0
    while is_running():
        tick_start = time.monotonic()
        fix = _sim_fix(samples, args.hz) if args.sim else _read_olympe_fix(drone)
        if recorder.active:
            recorder.record(fix, extra={"source": source})
        print(format_fix_line(fix), flush=True)
        samples += 1
        if args.count and samples >= args.count:
            break
        remaining = period_s - (time.monotonic() - tick_start)
        if remaining > 0.0:
            time.sleep(remaining)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    running = True

    def _stop_handler(_signum: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    recorder = GpsTrackRecorder()
    if args.csv is not None or args.jsonl is not None:
        recorder.start(csv_path=args.csv, jsonl_path=args.jsonl)

    drone = None
    if not args.sim:
        import olympe

        drone = olympe.Drone(args.ip)
        print(f"Connecting read-only to Parrot ANAFI at {args.ip}...", flush=True)
        if not drone.connect():
            recorder.stop()
            print(f"Failed to connect to ANAFI at {args.ip}", file=sys.stderr)
            return 1
        print("Connected. Streaming GPS telemetry (Ctrl+C to stop).", flush=True)
    else:
        print("Running offline simulated ANAFI GPS stream.", flush=True)

    try:
        _run_reader_loop(args, drone, recorder, lambda: running)
    finally:
        recorder.stop()
        if drone is not None:
            try:
                drone.disconnect()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
