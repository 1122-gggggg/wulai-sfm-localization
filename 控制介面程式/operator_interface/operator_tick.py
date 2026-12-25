"""Tick-cycle phases for the desktop operator interface.

The Tk callback is intentionally a small coordinator.  These helpers keep the
existing phase order visible while giving the stream, state, HUD, and render
paths independently testable boundaries.  ``app`` is an explicit dependency so
this module does not become an implicit-self mixin.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

from backend_contract import FailureReason
from operator_state import TrackerState
from operator_localization_config import (
    LIVE_STATUS_PATH,
    normalize_camera_axes,
    normalize_camera_forward,
)
from localization_result_ui import (
    annotate_ui_arrival_timing,
    estimated_camera_display_pose,
    localization_pose_timestamp,
    localization_result_is_weak,
    localization_result_display_seq,
    normalize_live_localization_result,
    reject_camera_attitude_outlier,
    validate_live_localization_result,
)
from operator_rendering import (
    _pts_sig,
    _route_sig,
    video_hud_summary_text,
    weak_pose_source_kind,
)
from status_file_writer import publish_status_file

if TYPE_CHECKING:
    from real_path_follow_controller import Pose


RollingEventFps = Callable[[list[float], float], tuple[list[float], float]]
NextTickDeadline = Callable[[float, float, float], tuple[float, int]]
StreamTerminalText = Callable[[object], str | None]


def _rolling_event_fps(
    event_times: list[float], now: float, window_s: float = 5.0,
) -> tuple[list[float], float]:
    """Return recent event timestamps and their observed delivery rate."""
    cutoff = float(now) - float(window_s)
    recent = [stamp for stamp in event_times if stamp >= cutoff]
    if len(recent) < 2:
        return recent, 0.0
    span = recent[-1] - recent[0]
    return recent, (len(recent) - 1) / span if span > 0.0 else 0.0


def _fps_readout(app: Any) -> tuple[str, float]:
    """FPS label and value to show: whole-pipeline rate when the app provides it."""
    provider = getattr(app, "_pipeline_fps", None)
    if callable(provider):
        label, value = provider()
        return str(label), float(value)
    return "定位 FPS", float(app.loc_fps)


def stream_terminal_text(stream_state: object) -> str | None:
    return {
        "EOF_HOLD": "影片已播完，保留最後一幀",
        "DECODE_ERROR_HOLD": "解碼錯誤，保留最後一幀",
    }.get(str(stream_state or ""))


def next_tick_deadline(
        previous_deadline: float, now: float, period_s: float) -> tuple[float, int]:
    """Advance a fixed-rate UI deadline without accumulating callback runtime."""
    deadline = float(previous_deadline)
    period = max(0.001, float(period_s))
    if deadline <= 0.0:
        deadline = float(now) + period
    while deadline <= now:
        deadline += period
    delay_ms = max(1, int(math.ceil((deadline - now) * 1000.0 - 1e-9)))
    return deadline, delay_ms


def _refresh_held_controls(app: Any) -> None:
    """Refresh held movement TTLs while Tk is still receiving input."""
    active_nudges = app._active_nudge_directions()
    if active_nudges and app._is_live_backend():
        # Backend TTL is refreshed only while Tk continues to observe a
        # physical hold. A frozen UI therefore decays to zero PCMD.
        try:
            app._backend_command("nudge_heartbeat", {"dirs": active_nudges})
        except Exception as exc:
            app._nudge_keys_held.clear()
            app._nudge_buttons_held.clear()
            app.write_log(f"微移 heartbeat 失敗，已清除輸入: {exc!r}")
    if app._stick_vector_active and app._is_live_backend():
        # Same contract as the button heartbeat: a frozen UI stops refreshing
        # the backend TTL, so a held stick decays to zero PCMD on its own.
        app._send_stick_vector(app.stick_left.value, app.stick_right.value)


def _fail_safe_dead_localizer(app: Any) -> None:
    localizer = getattr(app, "localizer", None)
    if localizer is None or not getattr(localizer, "unavailable", False):
        return
    if getattr(app, "_worker_exit_fail_safe_done", False):
        return
    fail_safe = getattr(getattr(app, "backend", None), "fail_safe", None)
    if not callable(fail_safe):
        return
    fail_safe(FailureReason.WORKER_EXIT)
    app._worker_exit_fail_safe_done = True
    write_log = getattr(app, "write_log", None)
    if callable(write_log):
        write_log("WORKER_EXIT: 定位 worker 已不可用，已 fail-safe")


#: Results normally arrive at ~15 Hz; this long without one while localization
#: is on is a stop that needs a reason in the log.
LOCALIZATION_OUTPUT_STALL_S = 2.0


def _stall_probe(call: Any) -> object:
    try:
        return call() if callable(call) else None
    except Exception as exc:  # diagnostics only; never break the UI tick
        return repr(exc)


def _log_localization_output_stall(app: Any, now: float | None = None) -> None:
    """Record, once per stall, which submit gate stopped localization output.

    Flight 2026-09-15 14:25:30: pose_result simply ended and no log said why.
    The fields mirror the gates in submit_current_frame_for_localization.
    """
    incident = getattr(getattr(app, "session_logs", None), "incident", None)
    last = getattr(app, "_last_loc_result_mono", None)
    if not callable(incident) or last is None:
        return
    current = time.monotonic() if now is None else float(now)
    since = current - float(last)
    inspecting = bool(getattr(app, "inspecting", False))
    stalled = inspecting and since >= LOCALIZATION_OUTPUT_STALL_S
    if stalled == bool(getattr(app, "_loc_output_stalled", False)):
        return
    app._loc_output_stalled = stalled
    fields: dict[str, Any] = {
        "resolved": not stalled,
        "inspecting": inspecting,
        "since_last_result_s": round(since, 3),
    }
    if stalled:
        localizer = getattr(app, "localizer", None)
        frame_stamp = float(getattr(app, "_video_frame_stamp", 0.0) or 0.0)
        fields.update(
            localizer_present=localizer is not None,
            localizer_unavailable=bool(getattr(localizer, "unavailable", False)),
            localizer_busy=_stall_probe(getattr(localizer, "busy", None)),
            video_frame_present=getattr(app, "video_frame", None) is not None,
            video_display_index=getattr(app, "video_display_index", None),
            last_submitted_index=getattr(app, "last_submitted_index", None),
            video_frame_age_s=round(current - frame_stamp, 3) if frame_stamp > 0 else None,
            zoom_paused=bool(getattr(app, "_zoom_localization_paused", False)),
            boot_holding=_stall_probe(getattr(app, "boot_holding", None)),
            lost_holding=_stall_probe(getattr(app, "lost_holding", None)),
            submit_ok=getattr(app, "_submit_ok", None),
            submit_skip_busy=getattr(app, "_submit_skip_busy", None),
            loc_health=getattr(app, "loc_health", None),
        )
    try:
        incident("localization_output_stalled", **fields)
    except Exception:  # Tier3: incident logging best-effort — keep fallback
        pass


def _hover_after_poll_failure(app: Any, incident: Any) -> None:
    try:
        clear_motion = getattr(app.backend, "nudge_clear", None)
        if callable(clear_motion):
            clear_motion(reason="backend_poll_failed")
        send_pcmd = getattr(app.backend, "send_pcmd", None)
        if callable(send_pcmd):
            hovered = bool(send_pcmd(
                0, 0, 0, 0, reason="backend_poll_failed_hover"
            ))
        else:
            state = getattr(app.backend, "state", None)
            if state is not None:
                state.tracker_state = TrackerState.HOVER
                state.last_command = "backend_poll_failed_hover"
            hovered = True
        if not hovered:
            raise RuntimeError("zero PCMD was rejected")
    except Exception as safe_exc:
        if callable(incident):
            try:
                incident(
                    "backend_poll_hover_failed",
                    error=repr(safe_exc),
                    resolved=False,
                )
            except Exception:  # Tier3: incident logging best-effort — keep fallback
                pass


def _poll_backend(app: Any) -> Any | None:
    """Poll telemetry; on failure hold zero without changing control owner."""
    try:
        return app.backend.poll()
    except Exception as exc:
        incident = getattr(getattr(app, "session_logs", None), "incident", None)
        if callable(incident):
            try:
                incident(
                    "backend_poll_failed",
                    error=repr(exc),
                    resolved=False,
                )
            except Exception:  # Tier3: incident logging best-effort — keep fallback
                pass
        try:
            app.write_log(f"BACKEND_POLL_FAILED: {exc!r}")
        except Exception:  # Tier3: log sink best-effort — keep fallback
            pass
        pause_auto = getattr(app, "_pause_integrated_auto", None)
        if callable(pause_auto):
            try:
                pause_auto("backend_poll_failed")
            except Exception:  # Tier3: pause AUTO best-effort — keep fallback
                pass
        cancel_gps = getattr(app, "_cancel_gps_mission", None)
        if callable(cancel_gps):
            try:
                cancel_gps("backend_poll_failed")
            except Exception:  # Tier3: cancel GPS best-effort — keep fallback
                pass
        _hover_after_poll_failure(app, incident)
        return None


def _handle_stick_override(app: Any, state: Any) -> None:
    """Reflect a physical SkyController handback in the operator HUD."""
    if not app._is_live_backend() or not hasattr(app, "control_owner_var"):
        return
    sticks_now = bool(getattr(app.backend, "pilot_sticks", False))
    prev = bool(getattr(app, "_prev_pilot_sticks", sticks_now))
    if sticks_now and not prev:
        count = int(getattr(app.backend, "stick_override_count", 0) or 0)
        last_cmd = str(getattr(state, "last_command", "") or "")
        if last_cmd == "stick_override" or count > 0:
            app.write_log("搖桿輸入偵測：控制權已強制交回遙控器搖桿")
            app.control_owner_var.set(
                "控制權: 搖桿 (動搖桿強制交回) — 按「恢復電腦控制」拿回"
            )
            app.backend.state.stream = "STICKS"
    elif (not sticks_now) and prev:
        app.control_owner_var.set("控制權: 電腦 (LIVE) — 動搖桿立即交回")
    app._prev_pilot_sticks = sticks_now


def _read_next_stream_frame(
    app: Any, *, now: float, hold_boot: bool, hold_lost: bool,
) -> Any | None:
    """Read one frame using the live latest-frame or replay pacing contract."""
    if app._is_live_backend():
        can_read = not hold_boot or app.video_frame is None
        if can_read:
            try:
                return app.video_stream.next_frame(only_new=True)
            except TypeError:
                return app.video_stream.next_frame()
        return None

    stream_due = now >= app.next_stream_frame_time
    can_read = stream_due and (
        not (hold_boot or hold_lost) or app.video_frame is None
    )
    if not can_read:
        return None
    frame = app.video_stream.next_frame()
    if frame is None:
        # The file decoder issues its next decode request and reports empty;
        # keep this source slot so the 5 ms pump retries it instead of
        # skipping a whole frame period.
        return None
    if app.next_stream_frame_time <= 0.0:
        app.next_stream_frame_time = now
    while app.next_stream_frame_time <= now:
        app.next_stream_frame_time += app.stream_period_s
    return frame


def _accept_stream_frame_data(
    app: Any,
    frame: Any,
    *,
    now: float,
    hold_boot: bool,
    rolling_event_fps: RollingEventFps,
) -> str:
    """Record one accepted frame and return the stream label it implies."""
    app.video_frame = frame
    app.video_display_index = max(0, app.video_stream.output_index - 1)
    app.video_display_frame_name = app.video_stream.last_frame_name
    app._video_frame_stamp = float(
        getattr(app.video_stream, "last_stamp", now) or now
    )
    app._video_frame_timing = dict(
        getattr(app.video_stream, "last_timing", {}) or {}
    )
    app.video_frame_fresh = not hold_boot
    app.stream_lost_since = None
    if hold_boot:
        return "HOLD_720P"
    elif app.inspecting:
        # Rolling 5s stream FPS (truth for "is the pipe real-time now?")
        # plus lifetime average for long-run stats.
        app.processed_frames += 1
        app._stream_frame_times.append(now)
        app._stream_frame_times, app.stream_fps_instant = rolling_event_fps(
            app._stream_frame_times, now
        )
        app.overall_fps = app.stream_fps_instant
        if app.inspect_start is not None:
            elapsed = now - app.inspect_start
            if elapsed > 0:
                app._lifetime_stream_fps = app.processed_frames / elapsed
        return "OK"
    else:
        return "PREVIEW"   # live preview, not yet in inspection


def _accept_stream_frame(
    app: Any,
    state: Any,
    frame: Any,
    *,
    now: float,
    hold_boot: bool,
    rolling_event_fps: RollingEventFps,
) -> Any:
    state.stream = _accept_stream_frame_data(
        app,
        frame,
        now=now,
        hold_boot=hold_boot,
        rolling_event_fps=rolling_event_fps,
    )
    return state


def _handle_missing_stream_frame(
    app: Any,
    state: Any,
    *,
    now: float,
    hold_boot: bool,
    hold_lost: bool,
) -> Any:
    """Apply the intentional hold, EOF, transport, and stale-frame states."""
    # only_new=True often returns None between 30 Hz frames — that is NOT
    # stream loss. Only declare LOST when we have no recent frame at all.
    if hold_boot and app.video_frame is not None:
        state.stream = "HOLD_720P"
    elif hold_lost and app.video_frame is not None:
        # Paused on purpose: the held frame is stale by design, so the
        # staleness failsafe below must not read it as transport loss.
        state.stream = "LOST_HOLD"
    elif (
        not app._is_live_backend()
        and bool(getattr(app.video_stream, "eof", False))
        and app.video_frame is not None
    ):
        state.stream = str(
            getattr(app.video_stream, "terminal_state", "EOF_HOLD")
        )
        app.stream_lost_since = None
    elif app.inspecting and app._is_live_backend():
        return _handle_live_missing_frame(app, state)
    elif app.inspecting:
        return _handle_replay_missing_frame(app, state, now=now)
    elif app.video_frame is not None:
        state.stream = "PREVIEW"
    else:
        state.stream = "WAIT"
    return state


def _handle_live_missing_frame(app: Any, state: Any) -> Any:
    # Live transport health is decided by the backend from the decoder's
    # newest frame age and duplicate-frame counter. The UI may deliberately
    # hold or render an older frame while localization is busy; that is not a
    # stream fault.
    if (
        str(getattr(state, "active_incident", ""))
        == FailureReason.STREAM_STALE.value
    ):
        pause_auto = getattr(app, "_pause_integrated_auto", None)
        if callable(pause_auto):
            try:
                pause_auto("stream_stale")
            except Exception:  # Tier3: fallback best-effort — keep pass
                pass
        return app.backend.state
    state.stream = "OK"
    return state


def _handle_replay_missing_frame(app: Any, state: Any, *, now: float) -> Any:
    age_s = (
        now - float(app._video_frame_stamp)
        if app.video_frame is not None and app._video_frame_stamp > 0
        else 1e9
    )
    # stale_s grabber default ~0.35; allow a bit more before hover failsafe
    if app.video_frame is not None and age_s < 0.75:
        state.stream = "OK"
        app.stream_lost_since = None
        # Hold last rolling estimate; do not inflate with fake frames.
        return state
    if app.stream_lost_since is None:
        app.stream_lost_since = time.monotonic()
        app.backend.stream_lost_hover(f"720p frame stale age_s={age_s:.2f}")
        app.write_log(f"STREAM_LOST_HOVER: 720p frame stale age_s={age_s:.2f}")
    return app.backend.state


def _update_stream(
    app: Any, state: Any, *, rolling_event_fps: RollingEventFps,
) -> Any:
    """Pull and classify the right-hand stream without changing flight state."""
    if getattr(app, "localizer", None) is None:
        app.video_frame_fresh = False
    if app.video_stream is None:
        if app.video_frame is None:
            state.stream = "NO_SOURCE"
        return state
    now = time.monotonic()
    hold_boot = app.inspecting and app.boot_holding()
    # LOST: freeze the file stream on the current frame so MegaLoc reacquires
    # from the scene a hovering aircraft would still be looking at.
    hold_lost = app.lost_holding()
    frame = _read_next_stream_frame(
        app, now=now, hold_boot=hold_boot, hold_lost=hold_lost
    )
    if frame is not None:
        return _accept_stream_frame(
            app,
            state,
            frame,
            now=now,
            hold_boot=hold_boot,
            rolling_event_fps=rolling_event_fps,
        )
    return _handle_missing_stream_frame(
        app, state, now=now, hold_boot=hold_boot, hold_lost=hold_lost
    )


def pump_localization_frame(app: Any) -> None:
    """Accept at most one new frame and submit it between render ticks."""
    if app.localizer is None or app.video_stream is None or not app.inspecting:
        return
    if app.boot_holding() or app.lost_holding():
        return
    now = time.monotonic()
    frame = _read_next_stream_frame(app, now=now, hold_boot=False, hold_lost=False)
    if frame is None:
        return
    _accept_stream_frame_data(
        app, frame, now=now, hold_boot=False, rolling_event_fps=_rolling_event_fps
    )
    app.submit_current_frame_for_localization()


def _update_state_and_history(app: Any, state: Any) -> Any:
    app.submit_current_frame_for_localization()
    app.submit_current_frame_for_detection()
    if app.localizer is not None:
        state = app.state_from_live(state)
    else:
        state = app.state_from_replay(state)
    app.current_state = state
    app.update_anafi_metrics(state)
    if (app.localizer is not None and app.live_new_pose) or (app.localizer is None):
        app.history.append(state.pose.copy())
        app.history_health.append(getattr(app, "loc_health", "OK"))
    if app.localizer is not None:
        # A result may have arrived on the independent 5 ms poll callback.
        # Consume its one-shot history notification only after this render tick.
        # The fresh-frame latch is consumed here too: pump_localization_frame
        # may accept frames between render ticks, and the video panel must not
        # lose its one-shot refresh notice before this tick renders it.
        app.live_new_pose = False
        app.video_frame_fresh = False
    app._update_age_readout(state)
    return state


def _record_worker_cuda(app: Any) -> None:
    """Persist the worker's measured CUDA identity once per session and distinct report."""
    info = getattr(app.localizer, "startup_info", None)
    cuda = info.get("cuda") if isinstance(info, dict) else None
    logs = getattr(app, "session_logs", None)
    if not isinstance(cuda, dict) or logs is None:
        return
    recorded = app.__dict__.get("_recorded_worker_cuda")
    if recorded is not None and recorded[0] is logs and recorded[1] == cuda:
        return
    # A failed write is retained in the session summary; do not retry per tick.
    app._recorded_worker_cuda = (logs, dict(cuda))
    logs.record_worker_cuda(cuda)


def _update_hud_startup(app: Any) -> None:
    localizer_ready = (
        app.localizer is None
        or bool(getattr(app.localizer, "ready", True))
    )
    if app.localizer is not None and localizer_ready:
        _record_worker_cuda(app)
    if app.localizer is not None and not localizer_ready:
        startup_error = getattr(app.localizer, "startup_error", None)
        text = "定位 worker 暖機重試中" if startup_error else "定位模型暖機中"
        app._set_loc_health_display(text=text, colour="#b26a00")
    elif (
        app.localizer is not None
        and not app.live_result_frame_name
        and not (app._loc_ok_count or app._loc_fail_count)
    ):
        info = getattr(app.localizer, "startup_info", {})
        device = info.get("device") if isinstance(info, dict) else None
        text = "定位就緒，等待首筆結果" if app.inspecting else "定位就緒，待開始"
        if device:
            text += f" ({str(device).upper()})"
        color = "#24733f" if device in (None, "cuda") else "#b26a00"
        app._set_loc_health_display(text=text, colour=color)


def _update_hud_idle(app: Any) -> None:
    # Idle labels are constant across ~30 Hz ticks. Tcl variable writes still
    # trigger widget/trace work even when the text is unchanged. This is only a
    # display key: telemetry/preflight/watchdogs keep running every tick.
    variables = (
        app.overall_fps_var,
        getattr(app, "loc_fps_var", None),
        getattr(app, "loc_latency_var", None),
        getattr(app, "loc_quality_var", None),
        getattr(app, "loc_recovery_var", None),
    )
    key = (tuple(id(variable) for variable in variables), getattr(app, "loc_recovery_text", None))
    if key == getattr(app, "_idle_hud_key", None):
        return
    app.overall_fps_var.set("串流 FPS - (待命，按開始定位)")
    if hasattr(app, "loc_fps_var"):
        app.loc_fps_var.set("定位 FPS -")
    if hasattr(app, "loc_latency_var"):
        app.loc_latency_var.set("wall_ms - | core - | e2e -")
    if hasattr(app, "loc_quality_var"):
        app.loc_quality_var.set("inliers -")
    if hasattr(app, "loc_recovery_var"):
        app.loc_recovery_var.set(app.loc_recovery_text)
    app._idle_hud_key = key


def _update_hud_active(
    app: Any,
    state: Any,
    *,
    rolling_event_fps: RollingEventFps,
    stream_terminal_text: StreamTerminalText,
) -> None:
    now_hud = time.monotonic()
    app._stream_frame_times, app.stream_fps_instant = rolling_event_fps(
        app._stream_frame_times, now_hud
    )
    app.live_result_times, app.loc_fps = rolling_event_fps(
        app.live_result_times, now_hud
    )
    last_hud_t = float(getattr(app, "_hud_text_last_update_t", 0.0) or 0.0)
    terminal_text = (
        None if app._is_live_backend() else stream_terminal_text(state.stream)
    )
    if terminal_text is None and (now_hud - last_hud_t) < 0.2:
        return
    app._hud_text_last_update_t = now_hud

    age_ms = (
        (now_hud - float(app._video_frame_stamp)) * 1000.0
        if app._video_frame_stamp > 0 else -1.0
    )
    if age_ms >= 0:
        quantized_age = int(round(age_ms / 50.0) * 50)
        age_txt = f"{quantized_age}"
    else:
        age_txt = "-"

    if terminal_text is not None:
        app.overall_fps_var.set(
            f"整體/串流 FPS 0.0 | {terminal_text} | 幀 {app.processed_frames}"
        )
        if hasattr(app, "loc_fps_var"):
            app.loc_fps_var.set(f"{_fps_readout(app)[0]} 0.0")
        if hasattr(app, "loc_latency_var"):
            app.loc_latency_var.set("wall_ms - | core - | e2e -")
    else:
        # Primary overall metric = 5s rolling stream FPS only.
        app.overall_fps = float(app.stream_fps_instant)
        life = float(getattr(app, "_lifetime_stream_fps", 0.0) or 0.0)
        app.overall_fps_var.set(
            f"整體/串流 FPS {app.stream_fps_instant:.1f} (5s滾動) | "
            f"stream_age {age_txt}ms | 累計 {life:.1f} | 幀 {app.processed_frames}"
        )
        # Refresh wall/core/age every tick (not only on new loc result).
        if hasattr(app, "loc_fps_var"):
            label, value = _fps_readout(app)
            app.loc_fps_var.set(f"{label} {value:.1f}")
    if terminal_text is None and hasattr(app, "loc_latency_var"):
        wall_txt = f"{app.loc_wall_ms:.1f}" if app.loc_wall_ms is not None else "-"
        core_txt = f"{app.loc_latency_ms:.1f}" if app.loc_latency_ms is not None else "-"
        e2e_txt = f"{app.loc_e2e_ms:.1f}" if app.loc_e2e_ms is not None else "-"
        app.loc_latency_var.set(
            f"wall_ms {wall_txt}ms | core {core_txt}ms | e2e {e2e_txt}ms"
        )
    if hasattr(app, "loc_recovery_var"):
        app.loc_recovery_var.set(app.loc_recovery_text)


def _update_hud_metrics(
    app: Any,
    state: Any,
    *,
    rolling_event_fps: RollingEventFps,
    stream_terminal_text: StreamTerminalText,
) -> None:
    if not hasattr(app, "overall_fps_var"):
        return
    _update_hud_startup(app)
    if not app.inspecting:
        _update_hud_idle(app)
        return
    # Returning to idle after active metrics must restore the standby labels.
    app._idle_hud_key = None
    _update_hud_active(
        app,
        state,
        rolling_event_fps=rolling_event_fps,
        stream_terminal_text=stream_terminal_text,
    )


def _map_dirty_key(app: Any, state: Any, *, width: int, height: int) -> tuple:
    if app.__dict__.get("_workmap_points_pending") and (
        time.monotonic() - app.__dict__.get("_workmap_points_redraw", 0.0)
        >= WORKMAP_POINTS_REDRAW_S
    ):
        app.workmap_points_version = app.__dict__.get("workmap_points_version", 0) + 1
        app._workmap_points_redraw = time.monotonic()
        app._workmap_points_pending = False
    pose_key = tuple(
        round(float(value), 4) if np.isfinite(value) else None
        for value in np.asarray(state.pose, dtype=float)
    )
    camera_forward_key = (
        tuple(round(float(value), 4) for value in app.camera_forward_world)
        if app.camera_forward_world is not None else None
    )
    camera_axes_key = (
        tuple(round(float(value), 4) for value in app.camera_axes_world.reshape(-1))
        if app.camera_axes_world is not None else None
    )
    estimate_key = None
    is_live = getattr(app, "_is_live_backend", None)
    if callable(is_live) and is_live():
        result = getattr(app, "live_result", None)
        estimate = estimated_camera_display_pose(result)
        if estimate is not None:
            # An estimate can expire without a new pose/history entry. Repaint
            # its stale label on that transition, not on every elapsed tick.
            estimate_key = (localization_result_display_seq(result), estimate.stale)
    gimbal_pitch = getattr(state, "gimbal_pitch_deg", None)
    gimbal_pitch_key = (
        round(float(gimbal_pitch), 1)
        if gimbal_pitch is not None and np.isfinite(gimbal_pitch) else None
    )
    raster = app.__dict__.get("_map_raster")
    return (
        app.map_base_key(width, height),
        0 if raster is None else raster.poll(),
        _pts_sig(app.history),
        tuple(getattr(app, "history_health", ())),
        _pts_sig(getattr(app, "history_weak", ())),
        tuple(getattr(app, "history_weak_health", ())),
        tuple(getattr(app, "history_weak_kind", ())),
        _route_sig(app.route_pts),
        _pts_sig(app.no_loc_markers),
        pose_key,
        camera_axes_key,
        camera_forward_key,
        app.__dict__.get("workmap_trajectory_version", 0),
        tuple(app.__dict__.get("workmap_mapping_diagnostics", {}).items()),
        # New paired localization results need a real map presentation before
        # delivery accounting, even when their rounded pose is unchanged.
        (
            app._segmentation_pipeline.result_key(getattr(app, "live_result", None))
            if getattr(app.__dict__.get("detector"), "task", "detect") == "segment"
            and app.__dict__.get("_segmentation_pipeline") is not None
            else None
        ),
        estimate_key,
        gimbal_pitch_key,
    )


def _video_dirty_key(app: Any, state: Any, *, width: int, height: int) -> tuple:
    live_backend = app._is_live_backend()
    flight_state = getattr(state, "flight_state", None) or getattr(state, "mode", None)
    return (
        # A held source keeps its pixels, but frame age/telemetry still repaint.
        float(getattr(app, "_video_frame_stamp", 0.0)),
        id(getattr(app, "video_frame", None)),
        tuple(app._video_diagnostic_lines()),
        # Exactly what the HUD prints: sub-display jitter in frame age, link
        # latency, fps, gimbal pitch and zoom must not repaint the panel.
        video_hud_summary_text(
            state, live_backend,
            getattr(getattr(app.backend, "aircraft_profile", None), "stream_latency_ms", None),
        ),
        live_backend,
        width,
        height,
        app.inspecting,
        app.loc_health,
        app.loc_health_inliers,
        None if app.loc_health_reproj is None else round(float(app.loc_health_reproj), 4),
        id(app.detection_result),
        app.video_display_index,
        app.video_display_frame_name,
        # Held frames stop changing the stamp; repaint the retry counter anyway.
        app.lost_holding(),
        0 if app.lost_hold is None else app.lost_hold.attempts,
        0 if app.lost_hold is None else app.lost_hold.max_attempts,
        # Major status: link / GPS / flight state / battery
        bool(getattr(state, "link_ok", True)),
        getattr(state, "gps_fixed", None),
        flight_state,
        round(float(getattr(state, "battery_pct", 100.0) or 0.0), 0),
        # Depth view: toggle, newest paired capture, finished render, 10 Hz age text.
        getattr(app.__dict__.get("_depth_inspector"), "view_token", lambda: None)(),
    )


#: A map repaint may take at most ~1/(1+factor) of the UI thread. In flight a
#: repaint costs 15 ms against 2 ms on the ground, so the fixed 50 ms gap let
#: it eat 30% of a 33 ms tick budget that also serves sticks and polling.
MAP_RENDER_MIN_GAP_S = 0.05
MAP_RENDER_MAX_GAP_S = 0.2
MAP_RENDER_COST_FACTOR = 5.0


def map_render_gap_s(paint_s: float) -> float:
    """Minimum spacing before the next paced map repaint, from the last cost."""
    return min(
        MAP_RENDER_MAX_GAP_S,
        max(MAP_RENDER_MIN_GAP_S, MAP_RENDER_COST_FACTOR * paint_s),
    )


def _render_if_dirty(app: Any, state: Any, *, profile: Any = None) -> None:
    detail = None if profile is None else profile.detail
    # `started` stays a plain float rather than tracking `detail`: one
    # perf_counter per render is free next to a panel repaint, and the parallel
    # Optional made every stage read as possibly-None to a type checker.
    width_map = max(300, app.map_label.winfo_width())
    height_map = max(1, app.map_label.winfo_height())
    width_video = max(300, app.video_label.winfo_width())
    height_video = max(1, app.video_label.winfo_height())
    # Map: re-render only when the view, flown history, drawn route or pose/quality
    # readouts changed. Between live fixes these are all static, so reuse the PhotoImage.
    started = time.perf_counter()
    map_key = _map_dirty_key(
        app, state, width=width_map, height=height_map
    )
    if detail is not None:
        now = time.perf_counter()
        detail("render_if_dirty.map_key", (now - started) * 1000.0)
        started = now
    video_key = _video_dirty_key(
        app, state, width=width_video, height=height_video
    )
    if detail is not None:
        now = time.perf_counter()
        detail("render_if_dirty.video_key", (now - started) * 1000.0)
        started = now
    map_dirty = map_key != app._map_dirty_key
    video_dirty = video_key != app._video_dirty_key
    if map_dirty:
        now = time.monotonic()
        previous = app._map_dirty_key
        # At most 20 Hz for moving trails, always the latest content. View
        # changes and estimate freshness are visible on this tick. This does
        # not gate localization publication, history, HUD or flight controls.
        freshness = None if map_key[-2] is None else map_key[-2][1]
        old_freshness = None if previous is None or previous[-2] is None else previous[-2][1]
        immediate = (
            previous is None or map_key[0] != previous[0]
            or freshness != old_freshness
        )
        if immediate or now >= float(getattr(app, "_map_render_next", 0.0)):
            paint_started = time.perf_counter()
            app.present_map(width_map, height_map, state)
            app._map_dirty_key = map_key
            app._map_render_next = time.monotonic() + map_render_gap_s(
                time.perf_counter() - paint_started
            )
            pipeline = app.__dict__.get("_segmentation_pipeline")
            if pipeline is not None and getattr(app.__dict__.get("detector"), "task", "detect") == "segment":
                pipeline.rendered("localization", app.__dict__.get("live_result"), time.monotonic())
        else:
            map_dirty = False
        if detail is not None and map_dirty:
            now = time.perf_counter()
            detail("render_if_dirty.map", (now - started) * 1000.0)
            started = now
    # Video presenter uploads only a new source/size. HUD age, telemetry,
    # detections and alerts are independently retained Canvas items, so a
    # held-source repaint does not resize, composite or upload video pixels.
    if video_dirty:
        app._video_dirty_key = video_key
        app.render_video(width_video, height_video, state)
        if detail is not None:
            detail("render_if_dirty.video", (time.perf_counter() - started) * 1000.0)


def _schedule_next_tick(app: Any, *, next_tick_deadline: NextTickDeadline) -> None:
    now = time.monotonic()
    app._next_tick_deadline, delay_ms = next_tick_deadline(
        app._next_tick_deadline, now, app._tick_period_s
    )
    app.after(delay_ms, app.tick)


#: How often the tick profile is summarised into the session telemetry log. One
#: line every few seconds, not one per tick: the point is a percentile over a
#: flight, and a per-tick record at 30 Hz would be its own load.
_TICK_PROFILE_EMIT_S = 5.0
#: Cap on retained per-stage samples between emits, so a stalled writer cannot
#: grow these lists without bound.
_TICK_PROFILE_MAX_SAMPLES = 2048


class _TickProfile:
    """Per-stage wall time for one UI tick.

    runbook 0b measured ui_poll_delay_ms p50 at 25 ms -- the same magnitude as
    the whole GPU inference -- with a worker duty cycle of 61.7%. The result is
    already in the client queue; that time is the Tk event loop being busy, and
    the loop is busy running this tick. The doc's per-tick render costs (2.1 ms
    map overlay, 2.5 ms video) do not add up to 25 ms, and its two cheap
    candidates are already implemented (_map_dirty_key / _video_dirty_key), so
    the next honest step is to measure which stage actually holds the loop
    rather than guess between the remaining options.

    Those numbers came from the simulated stream, whose ffmpeg read happens
    inline on the Tk thread; real flight feeds frames from an Olympe callback
    thread instead, so the runbook is explicit that the real-hardware number has
    to be taken separately. Emitting from here means one IMU飛行測試.sh flight
    produces it with no extra step.
    """

    __slots__ = ("app", "_t", "_stage", "_marks", "_details")

    def __init__(self, app: Any, stage: str) -> None:
        self.app = app
        self._t = time.perf_counter()
        self._stage = stage
        self._marks: list[tuple[str, float]] = []
        self._details: list[tuple[str, float]] = []

    def next(self, stage: str) -> str:
        """Close the running stage and return the name of the next one.

        The elapsed time belongs to the stage that just ran, not the one about
        to start, so it is filed under the name held before this call.
        """
        now = time.perf_counter()
        self._marks.append((self._stage, (now - self._t) * 1000.0))
        self._t = now
        self._stage = stage
        return stage

    def detail(self, name: str, elapsed_ms: float) -> None:
        """File a breakdown timing that runs *inside* one of the stages.

        Details are recorded next to the stages but deliberately kept out of
        ``_total``: they are components of their containing stage, so summing
        them in would count the same milliseconds twice. Names are dotted
        (``render_if_dirty.map``) to say which stage they decompose.
        """
        self._details.append((name, elapsed_ms))

    def finish(self) -> None:
        self.next(self._stage)
        samples = getattr(self.app, "_tick_profile_samples", None)
        if samples is None:
            samples = {}
            self.app._tick_profile_samples = samples
        total = 0.0
        for name, elapsed in self._marks:
            bucket = samples.setdefault(name, [])
            if len(bucket) < _TICK_PROFILE_MAX_SAMPLES:
                bucket.append(elapsed)
            total += elapsed
        for name, elapsed in self._details:
            bucket = samples.setdefault(name, [])
            if len(bucket) < _TICK_PROFILE_MAX_SAMPLES:
                bucket.append(elapsed)
        bucket = samples.setdefault("_total", [])
        if len(bucket) < _TICK_PROFILE_MAX_SAMPLES:
            bucket.append(total)
        _emit_tick_profile(self.app)


def _percentile(values: list[float], q: float = 0.5) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * len(ordered)) - 1))
    return round(ordered[index], 3)


def _emit_tick_profile(app: Any) -> None:
    now = time.monotonic()
    last = getattr(app, "_tick_profile_last_emit", None)
    if last is None:
        app._tick_profile_last_emit = now
        return
    if now - last < _TICK_PROFILE_EMIT_S:
        return
    app._tick_profile_last_emit = now
    samples: dict[str, list[float]] = getattr(app, "_tick_profile_samples", {}) or {}
    if not samples:
        return
    telemetry = getattr(getattr(app, "session_logs", None), "telemetry", None)
    if callable(telemetry):
        stages = {
            name: {"p50": _percentile(values), "p95": _percentile(values, 0.95)}
            for name, values in sorted(samples.items())
            if values
        }
        try:
            telemetry(
                "ui_tick_profile",
                window_s=round(now - last, 3),
                ticks=len(samples.get("_total") or ()),
                tick_period_ms=getattr(app, "tick_ms", None),
                stages=stages,
            )
        except Exception as exc:  # Tier3: diagnostics must never break the tick
            record = getattr(app, "_record_diagnostic_failure", None)
            if callable(record):
                record("ui_tick_profile", exc)
    samples.clear()


def _record_tick_failure(app: Any, *, stage: str, error: str) -> None:
    incident = getattr(getattr(app, "session_logs", None), "incident", None)
    if callable(incident):
        try:
            incident(
                "operator_tick_failed",
                stage=stage,
                error=error,
                resolved=False,
            )
        except Exception as incident_exc:
            try:
                app.write_log(
                    f"OPERATOR_TICK_INCIDENT_FAILED stage={stage} "
                    f"error={incident_exc!r}"
                )
            except Exception:  # Tier3: fallback best-effort — keep pass
                pass
    try:
        app.write_log(f"OPERATOR_TICK_FAILED stage={stage} error={error}")
    except Exception:  # Tier3: fallback best-effort — keep pass
        pass


def _handle_tick_failure(app: Any, *, stage: str, exc: Exception) -> None:
    """Record a failed UI stage and use the existing AUTO pause seam."""
    error = repr(exc)
    _record_tick_failure(app, stage=stage, error=error)
    reason = f"operator_tick_failed:{stage}"
    pause_auto = getattr(app, "_pause_integrated_auto", None)
    if callable(pause_auto):
        try:
            pause_auto(reason)
        except Exception as safety_exc:
            try:
                app.write_log(
                    f"OPERATOR_TICK_AUTO_PAUSE_FAILED stage={stage} "
                    f"error={safety_exc!r}"
                )
            except Exception:  # Tier3: fallback best-effort — keep pass
                pass
        return

    # Narrow test doubles or older integrations may expose only the backend's
    # existing fail-safe seam. Do not synthesize a real-flight command here.
    fail_safe = getattr(getattr(app, "backend", None), "fail_safe", None)
    if callable(fail_safe):
        try:
            fail_safe(FailureReason.INVALID_TELEMETRY)
        except Exception as safety_exc:
            try:
                app.write_log(
                    f"OPERATOR_TICK_FAIL_SAFE_FAILED stage={stage} "
                    f"error={safety_exc!r}"
                )
            except Exception:  # Tier3: fallback best-effort — keep pass
                pass


def _publish_live_result_state(app: Any, result: dict) -> None:
    app.live_result = result
    app.live_result_frame_name = str(result.get("frame_name", ""))
    app._apply_lost_hold_result(result)
    app.update_localization_metrics(result)
    pipeline = app.__dict__.get("_segmentation_pipeline")
    if pipeline is not None and getattr(app.__dict__.get("detector"), "task", "detect") == "segment":
        pipeline.receive("localization", result)
    now = time.monotonic()
    if now - app._last_status_write < 0.2:
        return
    app._last_status_write = now
    # result is a typed LocalizationResult on the live path (dict only in tests
    # and replay), and a frozen dataclass is not JSON serialisable -- every live
    # session logged diagnostic_write_failed and wrote no status file at all.
    payload = result.to_payload() if hasattr(result, "to_payload") else result
    try:
        text = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception as exc:
        app._record_diagnostic_failure(LIVE_STATUS_PATH, exc)
        return
    # The write itself runs on the status-file thread, never on the Tk tick.
    publish_status_file(app, LIVE_STATUS_PATH, text)


def _live_result_failed(app: Any, result: dict, *, invalid_success_pose: bool) -> bool:
    if result.get("success") and result.get("pose"):
        return False
    if invalid_success_pose:
        app.loc_health = "FAIL"
        app._record_no_loc()
    now = time.monotonic()
    if now - app._last_loc_fail_log >= 2.0:
        app._last_loc_fail_log = now
        error = result.get("error", "no pose")
        app.write_log(
            f"LIVE_LOCALIZE_FAIL (throttled) last={app.live_result_frame_name} "
            f"err={error} | ok={app._loc_ok_count} fail={app._loc_fail_count} "
            f"loc_fps={app.loc_fps:.1f} wall_ms={result.get('wall_ms')}"
        )
    return True


def _live_pose_is_continuous(app: Any, xyz: np.ndarray) -> bool:
    """Successful live poses publish without source-confirmation pause."""
    app._live_pending = None
    return True


def _update_live_camera_orientation(app: Any, result: dict, xyz: np.ndarray) -> None:
    camera_forward = normalize_camera_forward(result.get("camera_forward_world"))
    camera_axes = normalize_camera_axes(result.get("camera_axes_world"))
    app.camera_forward_world = camera_forward
    app.camera_axes_world = camera_axes
    _update_live_heading(app, camera_forward, xyz)


def _update_live_heading(
        app: Any, camera_forward: np.ndarray | None, xyz: np.ndarray) -> None:
    map_frame = getattr(app, "_integrated_auto_map_frame", None)
    if map_frame is None:
        map_frame = getattr(app, "_autonomy_map_frame", None)
    if camera_forward is not None:
        # Where the camera looks, whenever the localizer measured it. The
        # loaded site frame and the integrated AUTO frame share the same
        # measured basis; either beats reporting the travel direction as a
        # camera heading (they differ by ~77 deg median on the river map,
        # where the drone flies along the bank looking sideways).
        heading = (
            float(map_frame.heading(camera_forward))
            if map_frame is not None
            else math.atan2(float(camera_forward[2]), float(camera_forward[0]))
        )
        if math.isfinite(heading):
            app.live_heading = heading
        return
    if app.live_last_xyz is None:
        return
    displacement = xyz - app.live_last_xyz
    horizontal = (
        map_frame.horizontal_distance(displacement)
        if map_frame is not None
        else math.hypot(float(displacement[0]), float(displacement[2]))
    )
    if horizontal < 0.05:
        return
    app.live_heading = (
        float(map_frame.heading(displacement))
        if map_frame is not None
        else math.atan2(float(displacement[2]), float(displacement[0]))
    )


def _pose_result_field(result: dict, name: str, *, boolean: bool) -> Any:
    """Read an optional worker field with the same malformed-payload fallback."""
    try:
        value = result.get(name)
        return bool(value) if boolean else value
    except (AttributeError, KeyError, TypeError, ValueError):
        return False if boolean else None


def _make_autonomy_pose(result: dict, xyz: np.ndarray, heading: float, stamp: float) -> Pose:
    """Build one control pose carrying its source quality. No Tk, no mutation."""
    from real_path_follow_controller import Pose
    from operator_rendering import classify_localization_health
    try:
        health = classify_localization_health(result)
    except (AttributeError, KeyError, TypeError, ValueError):
        health = "LOST"
    direct_status = _pose_result_field(result, "direct_status", boolean=False)
    pose_status = _pose_result_field(result, "pose_status", boolean=False)
    reseed = _pose_result_field(result, "reseed_confirming", boolean=True)
    confirming = _pose_result_field(result, "pose_source_confirming", boolean=True)
    imu_bridge = _pose_result_field(result, "imu_bridge", boolean=True)
    success = _pose_result_field(result, "success", boolean=True)
    predicted_only = pose_status == "PREDICTED_ONLY"
    unknown_direct = (
        direct_status is not None
        and str(direct_status) not in {"FAST_TRACK", "RELOC_SEED", "VO_ONLY", "DEAD_RECKON"}
    )
    observed_statuses = {"FAST_TRACK", "RELOC_SEED", "VO_ONLY", "DEAD_RECKON"}
    if direct_status is None:
        position_observed = bool(success and not predicted_only and not imu_bridge and not confirming)
    else:
        position_observed = bool(
            success
            and str(direct_status) in observed_statuses
            and not predicted_only
            and not imu_bridge
            and not confirming
        )
    map_confirmed = bool(
        health == "OK"
        and success
        and not predicted_only
        and not imu_bridge
        and not confirming
        and not reseed
        and not unknown_direct
    )
    point = np.asarray(xyz, dtype=float).reshape(-1)[:3]
    pose = Pose(
        float(point[0]),
        float(point[1]),
        float(point[2]),
        yaw=float(heading),
        stamp=float(stamp),
        map_confirmed=map_confirmed,
        reseed_confirming=reseed,
        position_observed=position_observed,
    )
    held = _pose_result_field(result, "confidence_hold_active", boolean=True)
    if held and not confirming and (
        direct_status is None or str(direct_status) in observed_statuses
    ):
        pose.position_observed = True
    return pose


def _accept_live_pose(app: Any, result: dict, xyz: np.ndarray) -> None:
    _update_live_camera_orientation(app, result, xyz)
    app.live_last_xyz = xyz
    app.live_pose[:] = [
        float(xyz[0]),
        float(xyz[1]),
        float(xyz[2]),
        np.nan if app.live_heading is None else float(app.live_heading),
    ]
    app.live_locked = True
    app.live_new_pose = True
    bridged = (
        result.get("candidate_mode") in ("klt_bridge", "klt_fast")
        or result.get("pose_status") == "KLT_BRIDGED"
        or result.get("bridge")
    )
    if bridged:
        app.loc_bridge_run = int(getattr(app, "loc_bridge_run", 0) or 0) + 1
    else:
        app.loc_bridge_run = 0
    if app.boot_holding():
        app.boot_lock_done = True
        app.write_log(
            f"BOOT_INIT: live MegaLoc/PnP locked on {app.live_result_frame_name}"
        )
    heading = getattr(app, "live_heading", None)
    try:
        heading_value = float(heading) if heading is not None else float("nan")
    except (TypeError, ValueError, OverflowError):
        heading_value = float("nan")
    stamp = localization_pose_timestamp(result, arrival_mono=time.monotonic())
    if (
        stamp is not None
        and math.isfinite(heading_value)
        and all(math.isfinite(float(value)) for value in xyz[:3])
    ):
        app._autonomy_pose_snapshot = _make_autonomy_pose(result, xyz, heading_value, float(stamp))

def _weak_pose_heading(app: Any, result: dict) -> float | None:
    heading_value = float("nan")
    try:
        pose_value = result.get("pose")
        pose = pose_value if isinstance(pose_value, dict) else {}
        heading_value = float(pose.get("yaw_raw", float("nan")))
    except (TypeError, ValueError, OverflowError):
        heading_value = float("nan")
    if not math.isfinite(heading_value):
        try:
            heading_value = float(getattr(app, "live_heading", float("nan")))
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(heading_value):
            return None
    return heading_value


def _snapshot_weak_pose_for_autonomy(
    app: Any,
    result: dict,
    xyz: np.ndarray | None,
    *,
    require_success: bool = True,
) -> None:
    """Mirror a held weak or IMU-predicted fix into the AUTO pose snapshot only.

    The confidence hold keeps protecting live_pose / loc_health / boot state;
    this writes nothing but ``_autonomy_pose_snapshot``, and only while an
    autonomy coordinator with ``accept_weak_poses`` is attached. Lets the
    route loop keep flying toward the waypoints on VO-only or predicted IMU
    fixes after a visual lock.
    """
    coordinator = getattr(app, "_integrated_autonomy", None)
    if not bool(getattr(coordinator, "accept_weak_poses", False)):
        return
    try:
        ok = bool(result.get("success"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return
    if xyz is None or (require_success and not ok):
        return
    try:
        point = [float(value) for value in np.asarray(xyz, dtype=float).reshape(-1)[:3]]
    except (TypeError, ValueError):
        return
    if not all(math.isfinite(value) for value in point):
        return
    heading_value = _weak_pose_heading(app, result)
    if heading_value is None:
        return
    stamp = localization_pose_timestamp(result, arrival_mono=time.monotonic())
    if stamp is None:
        return
    try:
        stamp_value = float(stamp)
    except (TypeError, ValueError, OverflowError):
        return
    if not math.isfinite(stamp_value):
        return
    app._autonomy_pose_snapshot = _make_autonomy_pose(
        result, np.asarray(point, dtype=float), heading_value, stamp_value
    )

def _accept_predicted_pose(app: Any, result: dict, xyz: np.ndarray) -> None:
    """Show an IMU guess. Never a visual lock or BOOT fix."""
    pose_value = result.get("pose")
    pose = pose_value if isinstance(pose_value, dict) else {}
    yaw_raw = pose.get("yaw_raw")
    try:
        heading = float("nan") if yaw_raw is None else float(yaw_raw)
    except (TypeError, ValueError, OverflowError):
        heading = float("nan")
    if not math.isfinite(heading):
        heading = app.live_heading
    app.live_last_xyz = xyz
    app.live_pose[:] = [
        float(xyz[0]),
        float(xyz[1]),
        float(xyz[2]),
        np.nan if heading is None else float(heading),
    ]
    app.live_new_pose = True


#: Cap for the display-only weak trail. Same bound as the main history so one
#: long degraded stretch cannot grow either list without bound.
_WEAK_HISTORY_MAX = 300
#: Health label stored alongside every weak display point. This is the pure
#: classify_localization_health vocabulary (HEALTH_COLOR maps it to amber);
#: the internal live_pose health ("LOW") is a separate flight-control concern.
_WEAK_DISPLAY_HEALTH = "DEGRADED"


def _append_weak_history(app: Any, result: dict, point: np.ndarray,
                         trail: list, trail_health: list) -> None:
    trail.append(point.copy())
    trail_health.append(_WEAK_DISPLAY_HEALTH)
    trail_kind = getattr(app, "history_weak_kind", None)
    if isinstance(trail_kind, list):
        trail_kind.append(weak_pose_source_kind(result))
        while len(trail_kind) > _WEAK_HISTORY_MAX:
            trail_kind.pop(0)
    while len(trail) > _WEAK_HISTORY_MAX:
        trail.pop(0)
        if trail_health:
            trail_health.pop(0)


def _record_weak_display_pose(
    app: Any, result: dict, xyz: np.ndarray | None, *, require_success: bool = True,
) -> bool:
    """Mirror one weak pose into the display-only weak trail.

    Flight-control state (live_pose / live_last_xyz / live_heading) is never
    touched: the confidence hold keeps holding the last trustworthy pose for
    the controller while the map still shows every computed weak fix,
    including ones the hold gate swallows. Returns True when a point was
    recorded. A separate list (instead of releasing weak poses into history
    via _accept_live_pose) is what keeps the flight semantics bit-for-bit
    identical: _accept_live_pose writes the pose the autonomy gates consume.
    """
    if xyz is None:
        return False
    try:
        if require_success and not result.get("success"):
            return False
        if require_success and not localization_result_is_weak(result):
            return False
        point = np.asarray(xyz, dtype=float).reshape(-1)[:3]
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        app.write_log(f"WEAK_DISPLAY_SHAPE_FAILED: {exc!r}")
        return False
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        return False
    trail = getattr(app, "history_weak", None)
    trail_health = getattr(app, "history_weak_health", None)
    if not isinstance(trail, list) or not isinstance(trail_health, list):
        return False
    _append_weak_history(app, result, point, trail, trail_health)
    return True


def _map_up_for_attitude_check(app: Any) -> tuple[object, bool]:
    basis = getattr(app, "_map_axis_basis", None)
    if not callable(basis):
        return None, False
    try:
        _east, _north, up, measured = basis()
    except Exception:
        return None, False
    return up, bool(measured)


def _request_relocalize_after_attitude_reject(app: Any) -> None:
    request = getattr(app.localizer, "request_relocalize", None)
    if not callable(request):
        return
    try:
        request()
    except Exception as exc:
        app.write_log(f"MegaLoc recovery 請求失敗: {exc!r}")

#: Display-only session landmarks; avoid rebuilding cloud pixels every result.
WORKMAP_POINTS_REDRAW_S = 1.0


def reset_workmap_display(app: Any) -> None:
    """Discard session overlays without touching live pose or flight history."""
    app.workmap_points = {}
    app.workmap_point_rgb = {}
    app.workmap_points_version = app.__dict__.get("workmap_points_version", 0) + 1
    app.workmap_trajectories = {}
    app.workmap_trajectory_version = app.__dict__.get("workmap_trajectory_version", 0) + 1
    app.workmap_mapping_diagnostics = {}
    app._workmap_session_identity = None
    app._workmap_points_redraw = 0.0
    app._workmap_points_pending = False


def _ingest_workmap_session(app: Any, raw_result: Any) -> None:
    if not isinstance(raw_result, dict):
        return
    identity = (
        raw_result.get("workmap_session_id"),
        raw_result.get("workmap_session_dir"),
    )
    if any(value is not None for value in identity):
        if identity != app.__dict__.get("_workmap_session_identity"):
            reset_workmap_display(app)
            app._workmap_session_identity = identity
    diagnostics = app.__dict__.setdefault("workmap_mapping_diagnostics", {})
    for key in (
        "workmap_mapping_healthy", "workmap_mapping_state",
        "workmap_mapping_error", "workmap_output_source",
    ):
        if key in raw_result:
            diagnostics[key] = raw_result[key]


def _ingest_workmap_points(app: Any, raw_result: Any) -> None:
    """Merge the worker's session-landmark update into the map-pane overlay."""
    delta = raw_result.get("workmap_points") if isinstance(raw_result, dict) else None
    if not isinstance(delta, dict):
        return
    try:
        ids = [int(key) for key in delta["ids"]]
        xyz = np.asarray(delta["xyz"], dtype=float).reshape(-1, 3)
    except (KeyError, TypeError, ValueError):
        return
    if len(ids) != len(xyz) or not np.isfinite(xyz).all():
        return
    points = app.__dict__.setdefault("workmap_points", {})
    points.update(zip(ids, xyz))
    colors = app.__dict__.setdefault("workmap_point_rgb", {})
    for key, color in zip(ids, delta.get("rgb") or [None] * len(ids)):
        try:
            colors[key] = np.clip(np.asarray(color, dtype=float).reshape(3), 0, 255).astype(np.uint8)
        except (TypeError, ValueError):
            colors.pop(key, None)
    app._workmap_points_pending = True
    now = time.monotonic()
    if now - app.__dict__.get("_workmap_points_redraw", 0.0) >= WORKMAP_POINTS_REDRAW_S:
        app._workmap_points_redraw = now
        app.workmap_points_version = app.__dict__.get("workmap_points_version", 0) + 1
        app._workmap_points_pending = False


def _ingest_workmap_trajectory(app: Any, raw_result: Any) -> None:
    """Replace one aligned submap trail; this never publishes a flight pose."""
    update = raw_result.get("workmap_trajectory_backfill") if isinstance(raw_result, dict) else None
    if not isinstance(update, dict):
        return
    segment_id = update.get("segment_id")
    rows = update.get("points")
    if (
        type(segment_id) is not int or not 0 <= segment_id <= 2**63 - 1
        or not isinstance(rows, list) or not 1 <= len(rows) <= 300
    ):
        return
    points = []
    previous_ordinal = -1
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            return
        ordinal, x, y, z = row
        if type(ordinal) is not int or not previous_ordinal < ordinal <= 2**31 - 1:
            return
        coords = (x, y, z)
        if any(
            type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1_000_000
            for value in coords
        ):
            return
        points.append(tuple(float(value) for value in coords))
        previous_ordinal = ordinal
    trails = app.__dict__.setdefault("workmap_trajectories", {})
    trails[segment_id] = points
    app.workmap_trajectory_version = app.__dict__.get("workmap_trajectory_version", 0) + 1



def _report_result_shape_failure(
    app: Any, incident_name: str, log_label: str, exc: BaseException
) -> None:
    incident = getattr(getattr(app, "session_logs", None), "incident", None)
    if callable(incident):
        incident(incident_name, error=repr(exc), resolved=False)
    app.write_log(f"{log_label}: {exc!r}")


def _invalid_success_pose(app: Any, raw_result: Any, result: dict) -> bool:
    try:
        return bool(
            isinstance(raw_result, dict) and raw_result.get("success")
            and not result.get("success"))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:  # Tier1: success flag shape — narrow, no silent pass
        _report_result_shape_failure(
            app, "localization_success_shape_failed", "LOCALIZATION_SUCCESS_SHAPE_FAILED", exc
        )
        return False


def _confidence_flags(app: Any, result: dict) -> tuple[bool, bool]:
    try:
        return bool(result.get("confidence_hold_active")), bool(result.get("confidence_low"))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:  # Tier1: confidence hold shape — narrow, no silent pass
        _report_result_shape_failure(
            app,
            "localization_confidence_shape_failed",
            "LOCALIZATION_CONFIDENCE_SHAPE_FAILED",
            exc,
        )
        return False, False


def _confidence_hold_applies(app: Any, hold_active: bool, low: bool) -> bool:
    confidence_hold = getattr(app, "lost_hold", None)
    auto_flying = False
    try:
        auto_flying = bool(app._integrated_auto_active())
    except Exception:
        auto_flying = False
    return (not auto_flying) and (
        hold_active
        or (low and bool(getattr(confidence_hold, "hold_on_low_confidence", False)))
    )


def _handle_failed_live_result(app: Any, result: dict, xyz: np.ndarray | None) -> None:
    try:
        pose_status = result.get("pose_status")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:  # Tier1: pose_status shape — narrow, no silent pass
        _report_result_shape_failure(
            app, "localization_pose_status_shape_failed", "LOCALIZATION_POSE_STATUS_FAILED", exc
        )
        pose_status = None
    if pose_status == "PREDICTED_ONLY" and xyz is not None:
        # IMU guess: map trail always; AUTO snapshot only after a
        # visual lock, when accept_weak_poses is on.
        _record_weak_display_pose(
            app, result, xyz, require_success=False)
        _accept_predicted_pose(app, result, xyz)
        _snapshot_weak_pose_for_autonomy(
            app, result, xyz, require_success=False,
        )


def _process_live_result(
    app: Any,
    raw_result: Any,
    *,
    live_result_is_new: Callable[[Any, dict], bool],
    handle_localization_exception: Callable[[Any, dict], None],
    update_benchmark_status: Callable[[Any, dict], None],
    stabilize_result_pose: Callable[[Any, dict, np.ndarray | None], np.ndarray | None],
) -> None:
    _ingest_workmap_session(app, raw_result)
    _ingest_workmap_points(app, raw_result)
    _ingest_workmap_trajectory(app, raw_result)
    validated = validate_live_localization_result(raw_result)
    result, xyz = normalize_live_localization_result(validated)
    if not live_result_is_new(app, result):
        return
    annotate_ui_arrival_timing(result)
    handle_localization_exception(app, result)
    update_benchmark_status(app, result)
    map_up, map_up_measured = _map_up_for_attitude_check(app)
    result, xyz, attitude_rejected = reject_camera_attitude_outlier(
        result, xyz, map_up=map_up, map_up_measured=map_up_measured,
    )
    if attitude_rejected:
        _request_relocalize_after_attitude_reject(app)
    xyz = stabilize_result_pose(app, result, xyz)
    invalid_success_pose = _invalid_success_pose(app, raw_result, result)
    _publish_live_result_state(app, result)
    hold_active, low = _confidence_flags(app, result)
    if _confidence_hold_applies(app, hold_active, low):
        # Keep low-confidence and recovery-only poses in telemetry, but
        # hold the last trustworthy public pose until recovery releases.
        # Display still gets the weak fix: the mirror never touches the
        # flight pose, so the hold semantics stay exactly as they were.
        _record_weak_display_pose(app, result, xyz)
        # VO-flight opt-in: the AUTO snapshot still advances on weak fixes
        # so the route loop keeps flying toward the waypoints.
        _snapshot_weak_pose_for_autonomy(app, result, xyz)
        return
    if _live_result_failed(
            app, result, invalid_success_pose=invalid_success_pose,
    ):
        _handle_failed_live_result(app, result, xyz)
        return
    assert xyz is not None
    # Mirror weak fixes for the map before the jump gate: a rejected jump
    # still answered "where does the estimator think we are", and the weak
    # trail draws markers without a connecting line, so no false segment
    # is implied. Trustworthy poses are a no-op here.
    _record_weak_display_pose(app, result, xyz)
    if not _live_pose_is_continuous(app, xyz):
        return
    _accept_live_pose(app, result, xyz)
    depth_inspector = app.__dict__.get("_depth_inspector")
    if depth_inspector is not None:
        depth_inspector.receive(result)


def update_live_results(
    app: Any,
    *,
    live_result_is_new: Callable[[Any, dict], bool],
    handle_localization_exception: Callable[[Any, dict], None],
    update_benchmark_status: Callable[[Any, dict], None],
    stabilize_result_pose: Callable[[Any, dict, np.ndarray | None], np.ndarray | None],
) -> None:
    if app.localizer is None:
        return
    results = app.localizer.poll_results()
    if not getattr(app, "inspecting", True):
        return
    for raw_result in results:
        _process_live_result(
            app,
            raw_result,
            live_result_is_new=live_result_is_new,
            handle_localization_exception=handle_localization_exception,
            update_benchmark_status=update_benchmark_status,
            stabilize_result_pose=stabilize_result_pose,
        )


def _tick_gps_controller(app: Any) -> None:
    gps_ctrl = getattr(app, "_gps_controller", None)
    if gps_ctrl is not None:
        gps_ctrl.tick(time.monotonic())


def run_tick(
    app: Any,
    *,
    rolling_event_fps: RollingEventFps = _rolling_event_fps,
    next_tick_deadline: NextTickDeadline = next_tick_deadline,
    stream_terminal_text: StreamTerminalText = stream_terminal_text,
) -> None:
    """Run one UI cycle in the same order as the legacy callback."""
    app._preflight_tick_memo = {}
    stage = "drain_flight_command_results"
    # profile.next() closes the stage just run and returns the next stage name,
    # so `stage` still holds exactly what it did before at every point -- the
    # failure path below reports the same name it always did.
    profile = _TickProfile(app, stage)
    try:
        app._drain_flight_command_results()
        stage = profile.next("drain_integrated_autonomy_events")
        app._drain_integrated_autonomy_events()
        stage = profile.next("refresh_held_controls")
        _refresh_held_controls(app)
        stage = profile.next("poll_backend")
        state = _poll_backend(app)
        if state is None:
            # Poll failed: _poll_backend already paused AUTO and held zero PCMD
            # without changing the control owner. Every stage below reads
            # ``state``, so abandon the tick rather than run them on a stale or
            # absent one. No profile sample is filed -- a tick that ran four of
            # the stages is not a tick, and counting it would skew the very
            # per-stage statistics the profiler exists to produce. The ``finally``
            # below still schedules the next tick.
            return
        stage = profile.next("fail_safe_dead_localizer")
        _fail_safe_dead_localizer(app)
        stage = profile.next("handle_stick_override")
        _handle_stick_override(app, state)
        _tick_gps_controller(app)
        if getattr(app, "localizer", None) is None:
            app.video_frame_fresh = False
        stage = profile.next("update_boot_lock")
        app.update_boot_lock()
        stage = profile.next("update_live_results")
        app.update_live_results()
        _log_localization_output_stall(app)
        stage = profile.next("update_lost_hold")
        app.update_lost_hold()
        stage = profile.next("update_detection_results")
        app.update_detection_results()
        stage = profile.next("update_stream")
        state = _update_stream(app, state, rolling_event_fps=rolling_event_fps)
        stage = profile.next("update_state_and_history")
        state = _update_state_and_history(app, state)
        stage = profile.next("update_hud_metrics")
        _update_hud_metrics(
            app,
            state,
            rolling_event_fps=rolling_event_fps,
            stream_terminal_text=stream_terminal_text,
        )
        stage = profile.next("render_if_dirty")
        _render_if_dirty(app, state, profile=profile)
        profile.finish()
    except Exception as exc:
        _handle_tick_failure(app, stage=stage, exc=exc)
        raise
    finally:
        app._preflight_tick_memo = {}
        _schedule_next_tick(app, next_tick_deadline=next_tick_deadline)
