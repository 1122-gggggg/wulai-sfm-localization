"""Coordinator bridging GPS waypoint navigation into OperatorApp without bloating it."""

from __future__ import annotations

import time
import tkinter as tk
from typing import Any

from gps_mission import (
    GPS_AUTHORITY_DEFAULT_PCT,
    LiveGpsMission,
    SimulatedGpsMission,
    sticks_deflected,
)


class OperatorGpsController:
    """Owns GPS mission lifecycle, bidirectional GPS/map handoff, and stick override."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._gps_mission: LiveGpsMission | SimulatedGpsMission | None = None
        self._planner_window: Any = None
        self._pending_after_pc = False
        self._pending_pc_epoch: int | None = None
        self._pending_request: tuple[Any, Any, tuple[float, float, float] | None, int, bool] | None = None

    @property
    def active(self) -> bool:
        mission = self._gps_mission
        return bool(self._pending_after_pc or (mission is not None and mission.active))

    @property
    def pending_pc_handoff(self) -> bool:
        return self._pending_after_pc

    @property
    def window_open(self) -> bool:
        win = self._planner_window
        if win is None:
            return False
        try:
            if win.winfo_exists():
                return True
        except tk.TclError:
            pass
        self._planner_window = None
        return False

    def mission(self) -> LiveGpsMission | SimulatedGpsMission:
        need_live = bool(self.app._is_live_backend())
        current = self._gps_mission
        wrong_kind = (need_live and not isinstance(current, LiveGpsMission)) or (
            not need_live and not isinstance(current, SimulatedGpsMission)
        )
        if current is None or current.backend is not self.app.backend or wrong_kind:
            if current is not None and current.active:
                current.cancel("飛控來源已切換")
            current = (
                LiveGpsMission(self.app.backend)
                if need_live
                else SimulatedGpsMission(self.app.backend)
            )
            self._gps_mission = current
        return current

    def _clear_pending(self) -> tuple[Any, Any, tuple[float, float, float] | None, int, bool] | None:
        req = self._pending_request
        self._pending_after_pc = False
        self._pending_pc_epoch = None
        self._pending_request = None
        return req

    def _pilot_override(self) -> bool:
        backend = self.app.backend
        if bool(getattr(backend, "pilot_sticks", False)):
            return True
        override = getattr(backend, "pilot_override_active", None)
        return bool(override()) if callable(override) else False

    def _sticks_or_override(self) -> bool:
        return sticks_deflected(self.app.backend, allow_manual_handoff=True) or self._pilot_override()

    def _clear_manual_inputs(self) -> None:
        keys = self.app.__dict__.get("_nudge_keys_held")
        if keys is not None:
            keys.clear()
        buttons = self.app.__dict__.get("_nudge_buttons_held")
        if buttons is not None:
            buttons.clear()
        reset_sticks = getattr(self.app, "_reset_virtual_sticks", None)
        if callable(reset_sticks):
            reset_sticks()

    def _runtime_unavailable_reason(self) -> str | None:
        state_map = self.app.__dict__
        if state_map.get("_site_switching", False):
            return "場域／串流切換中"
        if state_map.get("_connect_live_busy", False):
            return "真機連線進行中"
        if state_map.get("_shutdown_in_progress", False):
            return "介面正在關閉"
        if not state_map.get("_runtime_available", True):
            return "定位／飛控 runtime 未連線"
        return None

    def open_planner(self) -> Any:
        state_map = self.app.__dict__
        if state_map.get("_site_switching", False) or state_map.get("_shutdown_in_progress", False):
            self.app.write_log("GPS 航點規劃無法開啟：系統正在切換或關閉")
            return None
        if self.window_open:
            win = self._planner_window
            win.deiconify()
            win.lift()
            win.focus_set()
            return win
        from gps_planner_ui import GpsMissionPlannerWindow

        win = GpsMissionPlannerWindow(self.app)
        self._planner_window = win
        return win

    def on_planner_closed(self, win: Any) -> None:
        if self._planner_window is win:
            self._planner_window = None

    def cancel(self, reason: str) -> None:
        if self._pending_after_pc:
            self._clear_pending()
            self.app.write_log(f"GPS 自動導航切換取消：{reason}")
        mission = self._gps_mission
        if mission is not None and mission.active:
            mission.cancel(reason)
            self.app.write_log(f"GPS 自動導航停止：{reason}")

    def _stop_map_autonomy_for_gps(self) -> None:
        cancel_auto = getattr(self.app, "_cancel_integrated_auto", None)
        coordinator = self.app.__dict__.get("_integrated_autonomy")
        if callable(cancel_auto):
            try:
                cancel_auto("switch_to_gps_nav", handoff_to_manual=False)
            except TypeError:
                cancel_auto("switch_to_gps_nav")
        if coordinator is not None:
            join = getattr(coordinator, "join", None)
            if callable(join):
                try:
                    join(timeout=0.5)
                except Exception:
                    pass
        plant = getattr(self.app.backend, "route_test_plant", None)
        if plant is not None and getattr(plant, "active", False):
            plant.finished = True
            self.app.backend.state.mode = "MANUAL"
            if not self.app._is_live_backend():
                self.app.backend.state.flight_state = "hovering"
        drain = getattr(self.app, "_drain_integrated_autonomy_events", None)
        if callable(drain):
            try:
                drain()
            except Exception:
                pass

    def _launch_after_pc_handoff(
        self,
        gps_m: LiveGpsMission | SimulatedGpsMission,
        plan: Any,
        params: Any,
        home: tuple[float, float, float] | None,
        authority_pct: int,
        is_rtl: bool,
    ) -> bool:
        now = time.monotonic()
        blocker = gps_m.blocker(
            now,
            None if is_rtl else plan,
            params,
            starting=True,
            allow_manual_handoff=True,
            home=home,
        )
        if blocker is not None:
            gps_m.cancel(blocker)
            self.app.write_log(f"GPS 自動導航無法啟動：{blocker}")
            return False
        self._pending_request = (plan, params, home, int(authority_pct), is_rtl)
        self._pending_after_pc = True
        self._pending_pc_epoch = getattr(self.app.backend, "_pulse_token", None)
        dispatched = self.app._get_command_coordinator().dispatch("pc_control", {})
        if not dispatched:
            self._clear_pending()
            gps_m.cancel("無法切換電腦控制")
            self.app.write_log("GPS 自動導航無法啟動：pc_control 派發失敗")
            return False
        self.app.write_log("GPS 自動導航：正在由手動切換為電腦控制（動搖桿立即中斷）")
        return True

    def _launch_task(
        self,
        plan: Any,
        params: Any,
        *,
        home: tuple[float, float, float] | None,
        authority_pct: int,
        is_rtl: bool,
    ) -> bool:
        blocked = self._runtime_unavailable_reason()
        if blocked is not None:
            self.app.write_log(f"GPS 自動導航無法啟動：{blocked}")
            return False
        if sticks_deflected(self.app.backend, allow_manual_handoff=True):
            self.app.write_log("GPS 自動導航無法啟動：偵測到搖桿操作，維持手動控制")
            return False
        self._stop_map_autonomy_for_gps()
        self._clear_manual_inputs()
        gps_m = self.mission()
        gps_m.authority_pct = int(authority_pct)
        if gps_m.active:
            gps_m.cancel("restart")

        manual_owner = bool(self.app._is_live_backend()) and (
            getattr(self.app.backend.state, "control_owner", None) != "PC"
            or self._pilot_override()
        )
        if manual_owner:
            return self._launch_after_pc_handoff(gps_m, plan, params, home, authority_pct, is_rtl)

        now = time.monotonic()
        started = (
            gps_m.start_rtl(params, now, home=home)
            if is_rtl
            else gps_m.start(plan, params, now, home=home)
        )
        self.app.write_log(f"GPS 自動導航：{'已啟動' if started else gps_m.reason}")
        return started

    def start_mission(
        self,
        plan: Any,
        params: Any,
        *,
        home: tuple[float, float, float] | None = None,
        authority_pct: int = GPS_AUTHORITY_DEFAULT_PCT,
    ) -> bool:
        return self._launch_task(
            plan, params, home=home, authority_pct=authority_pct, is_rtl=False
        )

    def start_rtl(
        self,
        params: Any,
        *,
        home: tuple[float, float, float] | None = None,
        authority_pct: int = GPS_AUTHORITY_DEFAULT_PCT,
    ) -> bool:
        return self._launch_task(
            None, params, home=home, authority_pct=authority_pct, is_rtl=True
        )

    def _hover_on_handoff(self) -> None:
        if not self.app._is_live_backend():
            return
        if getattr(self.app.backend.state, "control_owner", None) != "PC":
            return
        send_pcmd = getattr(self.app.backend, "send_pcmd", None)
        if callable(send_pcmd):
            try:
                send_pcmd(0, 0, 0, 0, reason="gps_to_map_handoff_hover")
            except Exception:
                pass

    def _ensure_route_bound_for_handoff(self) -> Any:
        route_lock = self.app.__dict__.get("mission_route_lock")
        if route_lock is None:
            return None
        if route_lock.snapshot is not None:
            return route_lock.snapshot
        displayed = self.app.__dict__.get("_displayed_route_snapshot")
        binder = getattr(self.app, "_bind_route_snapshot_for_auto", None)
        if displayed is not None and callable(binder):
            try:
                binder(displayed)
            except Exception:
                return None
        return route_lock.snapshot

    def _ensure_sim_airborne(self) -> None:
        if self.app._is_live_backend():
            return
        state = getattr(self.app.backend, "state", None)
        if state is None:
            return
        fs = str(getattr(state, "flight_state", "") or "").rsplit(".", 1)[-1].lower()
        if fs not in {"hovering", "flying"}:
            state.flight_state = "hovering"

    def switch_to_map_localization(self, *, source: str = "operator_ui") -> bool:
        blocked = self._runtime_unavailable_reason()
        if blocked is not None:
            self.app.write_log(f"無法切換至建圖視覺導航：{blocked}")
            return False
        stick_active = sticks_deflected(self.app.backend, allow_manual_handoff=True) or (
            source != "operator_ui" and self._pilot_override()
        )
        if stick_active:
            self.cancel("pilot_override")
            self.app.write_log("偵測到搖桿操作，維持手動控制")
            return False
        self.cancel(f"switch_to_map:{source}")
        self._hover_on_handoff()
        start_feeds = getattr(self.app, "_start_feeds_for_auto", None)
        if callable(start_feeds):
            start_feeds()
        self._ensure_sim_airborne()
        snapshot = self._ensure_route_bound_for_handoff()
        is_auto = getattr(self.app, "_integrated_auto_active", None)
        if callable(is_auto) and is_auto():
            if self.app.__dict__.get("_auto_paused", False):
                self.app._resume_integrated_auto()
            return True
        preflight_blocked = getattr(self.app, "_preflight_blocks_flight_command", None)
        if snapshot is not None and callable(preflight_blocked) and not preflight_blocked("start_auto"):
            self.app.send("start_auto")
            active_now = bool(callable(is_auto) and is_auto())
            self.app.write_log(
                f"已從 GPS 模式切至建圖視覺{'導航' if active_now else '定位懸停'}（來源：{source}）"
            )
            return active_now or bool(getattr(self.app, "inspecting", False))
        self.app.write_log(f"已停止 GPS 並切換至建圖視覺定位懸停（來源：{source}）")
        return bool(getattr(self.app, "inspecting", False))

    def on_backend_command_finished(
        self, command: str, result: object | None, error: str | None
    ) -> None:
        if command not in {"pc_control", "resume_pc"} or not self._pending_after_pc:
            return
        expected_epoch = self._pending_pc_epoch
        req = self._clear_pending()
        same_epoch = (
            expected_epoch is None
            or getattr(self.app.backend, "_pulse_token", None) == expected_epoch
        )
        if (
            req is None
            or error is not None
            or result is not True
            or not same_epoch
            or self._sticks_or_override()
        ):
            self.app.write_log("GPS 自動導航已取消：無法取得電腦控制權（維持手動模式）")
            return
        plan, params, home, authority_pct, is_rtl = req
        gps_m = self.mission()
        gps_m.authority_pct = authority_pct
        now = time.monotonic()
        started = (
            gps_m.start_rtl(params, now, home=home)
            if is_rtl
            else gps_m.start(plan, params, now, home=home)
        )
        self.app.write_log(f"GPS 自動導航：{'已啟動' if started else gps_m.reason}")

    def tick(self, now: float) -> None:
        if self.app.__dict__.get("_shutdown_in_progress", False):
            self.cancel("ui_window_close")
            return
        if self.active and self._sticks_or_override():
            self.cancel("pilot_override")
            if self.app._is_live_backend() and not bool(
                getattr(self.app.backend, "pilot_sticks", False)
            ):
                self.app._get_command_coordinator().dispatch("manual", {})
        mission = self._gps_mission
        if mission is not None and mission.active:
            mission.tick(now)
            if not mission.active:
                if mission.reason == "handoff_map_localization" and not self._sticks_or_override():
                    self.app.write_log("GPS 航點已到達：自動切換至建圖視覺導航模式")
                    self.switch_to_map_localization(source="gps_waypoint_arrival")
                else:
                    self.app.write_log(f"GPS 自動導航結束：{mission.reason}")
        if self.window_open:
            try:
                self._planner_window.refresh_live_state()
            except tk.TclError:
                self._planner_window = None

    def reset_for_runtime_switch(self) -> None:
        self.cancel("runtime_switch")
        self._gps_mission = None

    def stop_background(self) -> None:
        """Thread-safe cleanup for shutdown workers (no Tk widget calls)."""
        self.cancel("ui_window_close")
        win = self._planner_window
        if win is None:
            return
        tile_mgr = getattr(win, "tile_manager", None)
        if tile_mgr is not None:
            try:
                tile_mgr.close()
            except Exception:
                pass
        recorder = getattr(win, "recorder", None)
        if recorder is not None:
            try:
                recorder.stop()
            except Exception:
                pass

    def close(self) -> None:
        """Main-thread cleanup closing planner window and cancelling active mission."""
        self.cancel("ui_window_close")
        win = self._planner_window
        self._planner_window = None
        if win is not None:
            try:
                win.close()
            except Exception:
                pass
