"""ArduPilot-style GPS Waypoint Mission Planner with Live Satellite Imagery."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from PIL import ImageTk

from ardupilot_nav import (
    MissionCommand,
    MissionPlan,
    NavParams,
    WaypointItem,
    WaypointNavigator,
    YawBehavior,
    generate_survey_grid,
)
from gps_mission import (
    GPS_AUTHORITY_DEFAULT_PCT,
    GPS_AUTHORITY_MAX_PCT,
    GPS_AUTHORITY_MIN_PCT,
    effective_fence_limits,
)
from gps_telemetry import (
    GpsFix,
    GpsTrackRecorder,
    haversine_distance_m,
    ned_to_llh,
    read_gps_fix,
    wrap_360,
)
from operator_ui_style import (
    FONT_SMALL,
    FONT_SMALL_BOLD,
    ON_STATE,
    STATE_GOOD,
    STATE_NEUTRAL,
    STATE_WARNING,
    VIEWPORT_DARK_BG,
)
from satellite_tiles import (
    PROVIDER_OPTIONS,
    TILE_PROVIDERS,
    SatelliteTileManager,
    lat_lon_to_world_px,
    meters_per_pixel,
    provider_key_from_label,
    world_px_to_lat_lon,
)

_YAW_BEHAVIOR_LABELS = (
    "0: 保持航向不轉動 (NEVER_CHANGE)",
    "1: 機頭朝向下一航點 (FACE_NEXT_WP)",
    "2: 朝下一航點・RTL 除外 (EXCEPT_RTL)",
    "3: 機頭沿 GPS 軌跡方向 (ALONG_COURSE)",
)

_COMMAND_NAMES = (
    "WAYPOINT",
    "SPLINE_WAYPOINT",
    "LOITER_TIME",
    "RTL",
    "DO_CHANGE_SPEED",
    "LAND",
)


class GpsMissionPlannerWindow(tk.Toplevel):
    """Interactive ArduPilot GPS mission planner, satellite map monitor, and auto-flight console."""

    def __init__(self, app: Any, *, enable_tile_network: bool = True) -> None:
        super().__init__(app)
        self.app = app
        self.title("ArduPilot GPS 衛星圖路徑規劃與自動導航")
        self.geometry("1240x820")
        self.minsize(980, 660)

        self.plan = MissionPlan()
        self.params = NavParams()
        self.recorder = GpsTrackRecorder()

        live_home = self._live_home()
        default_home = live_home or self._initial_home()
        self._map_center_lat = default_home[0]
        self._map_center_lon = default_home[1]
        self._map_zoom = 18
        self._last_canvas_size = (560, 440)
        self._drag_anchor: tuple[int, int, float, float] | None = None
        self._tiles_dirty = False
        self._tile_poll_after_id: str | None = None
        self._map_bg_photo: ImageTk.PhotoImage | None = None

        self.tile_manager = SatelliteTileManager(
            enable_network=enable_tile_network,
            on_tile_ready=self._mark_tiles_dirty,
        )

        self.home_lat_var = tk.StringVar(master=self, value=f"{default_home[0]:.6f}")
        self.home_lon_var = tk.StringVar(master=self, value=f"{default_home[1]:.6f}")
        self.home_alt_var = tk.StringVar(master=self, value=f"{default_home[2]:.1f}")
        self._placeholder_home = self._home_text() if live_home is None else None

        self.provider_var = tk.StringVar(master=self, value=PROVIDER_OPTIONS[0][1])
        self.cursor_gps_var = tk.StringVar(
            master=self, value="游標 GPS：移動滑鼠至衛星圖查看座標（左鍵加點｜右鍵拖曳｜滾輪縮放）"
        )
        self.telemetry_var = tk.StringVar(master=self, value="GPS：等待讀回…")
        self.summary_var = tk.StringVar(master=self, value="航線統計：0 個航點")
        self.mission_status_var = tk.StringVar(master=self, value="導航狀態：待命")
        self.record_btn_var = tk.StringVar(master=self, value="開始 GPS CSV 紀錄")

        self.cmd_var = tk.StringVar(master=self, value="WAYPOINT")
        self.lat_var = tk.StringVar(master=self, value=f"{default_home[0] + 0.00018:.6f}")
        self.lon_var = tk.StringVar(master=self, value=f"{default_home[1] + 0.00018:.6f}")
        self.alt_var = tk.StringVar(master=self, value="12.0")
        self.hold_var = tk.StringVar(master=self, value="0.0")
        self.yaw_var = tk.StringVar(master=self, value="")
        self.switch_to_map_var = tk.BooleanVar(master=self, value=False)

        self.speed_var = tk.StringVar(master=self, value=f"{self.params.wpnav_speed_mps:.1f}")
        self.accel_var = tk.StringVar(master=self, value=f"{self.params.wpnav_accel_mps2:.1f}")
        self.jerk_var = tk.StringVar(master=self, value=f"{self.params.wpnav_jerk_mps3:.1f}")
        self.radius_var = tk.StringVar(master=self, value=f"{self.params.wpnav_radius_m:.1f}")
        self.yaw_behavior_var = tk.StringVar(master=self, value=_YAW_BEHAVIOR_LABELS[1])
        self.fence_radius_var = tk.StringVar(master=self, value=f"{self.params.fence_radius_m:.0f}")
        self.fence_alt_var = tk.StringVar(master=self, value=f"{self.params.fence_alt_max_m:.0f}")
        self.rtl_alt_var = tk.StringVar(master=self, value=f"{self.params.rtl_alt_m:.1f}")
        self.authority_var = tk.StringVar(master=self, value=str(GPS_AUTHORITY_DEFAULT_PCT))

        self.survey_width_var = tk.StringVar(master=self, value="40")
        self.survey_length_var = tk.StringVar(master=self, value="50")
        self.survey_spacing_var = tk.StringVar(master=self, value="15")
        self.survey_alt_var = tk.StringVar(master=self, value="15")
        self.survey_heading_var = tk.StringVar(master=self, value="0")
        self.survey_spline_var = tk.BooleanVar(master=self, value=True)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_live_state()
        self._tile_poll_after_id = self.after(120, self._poll_tile_updates)

    def _mark_tiles_dirty(self) -> None:
        self._tiles_dirty = True

    def _poll_tile_updates(self) -> None:
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if self._tiles_dirty:
            self._tiles_dirty = False
            self._redraw_canvas()
        self._tile_poll_after_id = self.after(120, self._poll_tile_updates)

    def _active_provider_key(self) -> str:
        return provider_key_from_label(self.provider_var.get())

    def _initial_home(self) -> tuple[float, float, float]:
        gps_m = self.app._gps()
        fix = read_gps_fix(self.app.current_state)
        if fix.has_fix and fix.latitude_deg is not None and fix.longitude_deg is not None:
            return (
                float(fix.latitude_deg),
                float(fix.longitude_deg),
                0.0 if fix.altitude_amsl_m is None else float(fix.altitude_amsl_m),
            )
        home = getattr(gps_m, "home", None)
        if isinstance(home, tuple) and len(home) == 3:
            return home
        return (22.627300, 120.301400, 2.0)

    def _live_home(self) -> tuple[float, float, float] | None:
        """Return the takeoff point if airborne, else the current fix; None without a live fix."""
        if not self.app._is_live_backend():
            return None
        backend = self.app.backend
        state = backend.state
        fix = read_gps_fix(state)
        if not fix.has_fix:
            return None
        amsl = 0.0 if fix.altitude_amsl_m is None else fix.altitude_amsl_m
        flight_state = str(getattr(state, "flight_state", "")).rsplit(".", 1)[-1].lower()
        refresh = getattr(backend, "_refresh_home_state", None)
        if flight_state in {"hovering", "flying"} and callable(refresh):
            refresh()
            takeoff = GpsFix(
                latitude_deg=backend._home_latitude_deg, longitude_deg=backend._home_longitude_deg
            )
            if state.home_valid is True and takeoff.valid_coordinates:
                return (
                    takeoff.latitude_deg,
                    takeoff.longitude_deg,
                    amsl - (fix.rel_altitude_m or 0.0),
                )
        return (fix.latitude_deg, fix.longitude_deg, amsl)

    def _home_text(self) -> tuple[str, str, str]:
        return (self.home_lat_var.get(), self.home_lon_var.get(), self.home_alt_var.get())

    def _replace_placeholder_home(self) -> None:
        """Adopt the first live Home once, unless the operator already edited Home."""
        placeholder = self._placeholder_home
        if placeholder is None:
            return
        if self._home_text() != placeholder:
            self._placeholder_home = None
            return
        home = self._live_home()
        if home is None:
            return
        self._placeholder_home = None
        self.home_lat_var.set(f"{home[0]:.6f}")
        self.home_lon_var.set(f"{home[1]:.6f}")
        self.home_alt_var.set(f"{home[2]:.1f}")
        if (f"{self._map_center_lat:.6f}", f"{self._map_center_lon:.6f}") == placeholder[:2]:
            self._map_center_lat, self._map_center_lon = home[0], home[1]
        self._refresh_table_and_canvas()
        self.app.write_log(f"GPS 規劃：已定位，Home 自動設為 {home[0]:.6f}, {home[1]:.6f}")

    def _home_tuple(self) -> tuple[float, float, float]:
        try:
            lat = float(self.home_lat_var.get())
            lon = float(self.home_lon_var.get())
            alt = float(self.home_alt_var.get() or 0.0)
            if math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt):
                return (lat, lon, alt)
        except ValueError:
            pass
        return (22.627300, 120.301400, 2.0)

    def _read_params_from_ui(self) -> NavParams:
        def _f(var: tk.StringVar, default: float, lo: float, hi: float) -> float:
            try:
                v = float(var.get())
                if math.isfinite(v):
                    return max(lo, min(hi, v))
            except ValueError:
                pass
            return default

        yaw_idx = 1
        raw_yb = self.yaw_behavior_var.get().strip()
        if raw_yb and raw_yb[0].isdigit():
            yaw_idx = max(0, min(3, int(raw_yb[0])))
        self.params = NavParams(
            wpnav_speed_mps=_f(self.speed_var, 2.0, 0.3, 6.0),
            wpnav_accel_mps2=_f(self.accel_var, 1.0, 0.2, 3.0),
            wpnav_jerk_mps3=_f(self.jerk_var, 2.0, 0.4, 8.0),
            wpnav_radius_m=_f(self.radius_var, 2.0, 0.5, 15.0),
            wp_yaw_behavior=YawBehavior(yaw_idx),
            fence_radius_m=_f(self.fence_radius_var, 100.0, 10.0, 500.0),
            fence_alt_max_m=_f(self.fence_alt_var, 50.0, 3.0, 120.0),
            rtl_alt_m=_f(self.rtl_alt_var, 15.0, 3.0, 80.0),
        )
        return self.params

    def _authority_pct(self) -> int:
        try:
            raw = int(round(float(self.authority_var.get())))
        except ValueError:
            raw = GPS_AUTHORITY_DEFAULT_PCT
        pct = max(GPS_AUTHORITY_MIN_PCT, min(GPS_AUTHORITY_MAX_PCT, raw))
        self.authority_var.set(str(pct))
        return pct

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(10, 6))
        top.pack(fill="x")
        self.telemetry_label = tk.Label(
            top,
            textvariable=self.telemetry_var,
            bg=STATE_NEUTRAL,
            fg=ON_STATE,
            font=FONT_SMALL_BOLD,
            anchor="w",
            padx=8,
            pady=4,
        )
        self.telemetry_label.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(top, text="設目前位置為 Home", command=self.set_current_as_home).pack(
            side="left", padx=2
        )
        ttk.Button(top, text="記錄目前 GPS 為航點", command=self.record_current_gps_as_waypoint).pack(
            side="left", padx=2
        )
        ttk.Button(top, textvariable=self.record_btn_var, command=self.toggle_csv_recording).pack(
            side="left", padx=2
        )

        home_bar = ttk.Frame(self, padding=(10, 2))
        home_bar.pack(fill="x")
        ttk.Label(home_bar, text="Home 緯度", font=FONT_SMALL).pack(side="left")
        lat_entry = ttk.Entry(home_bar, width=11, textvariable=self.home_lat_var)
        lat_entry.pack(side="left", padx=(3, 6))
        lat_entry.bind("<Return>", lambda _e: self.center_map_on_home())
        ttk.Label(home_bar, text="經度", font=FONT_SMALL).pack(side="left")
        lon_entry = ttk.Entry(home_bar, width=11, textvariable=self.home_lon_var)
        lon_entry.pack(side="left", padx=(3, 6))
        lon_entry.bind("<Return>", lambda _e: self.center_map_on_home())
        ttk.Label(home_bar, text="AMSL(m)", font=FONT_SMALL).pack(side="left")
        ttk.Entry(home_bar, width=6, textvariable=self.home_alt_var).pack(side="left", padx=(3, 6))
        ttk.Button(home_bar, text="移至 Home", command=self.center_map_on_home).pack(
            side="left", padx=(0, 10)
        )
        ttk.Label(home_bar, textvariable=self.summary_var, font=FONT_SMALL_BOLD).pack(side="left")

        body = ttk.Frame(self, padding=(10, 4))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(
            body,
            text="衛星雲圖航點規劃（左鍵點擊新增航點｜右鍵拖曳平移｜滾輪縮放）",
            padding=6,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        map_bar = ttk.Frame(left)
        map_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(map_bar, text="衛星圖源", font=FONT_SMALL_BOLD).pack(side="left")
        self.provider_combo = ttk.Combobox(
            map_bar,
            textvariable=self.provider_var,
            values=[label for _key, label in PROVIDER_OPTIONS],
            state="readonly",
            width=34,
        )
        self.provider_combo.pack(side="left", padx=(4, 6))
        self.provider_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_provider_changed())
        ttk.Button(map_bar, text="放大 +", command=lambda: self._adjust_zoom(+1)).pack(
            side="left", padx=2
        )
        ttk.Button(map_bar, text="縮小 -", command=lambda: self._adjust_zoom(-1)).pack(
            side="left", padx=2
        )
        ttk.Button(map_bar, text="定位無人機", command=self.center_map_on_drone).pack(
            side="left", padx=2
        )
        ttk.Button(map_bar, text="離線預載圖磚", command=self.prefetch_visible_tiles).pack(
            side="left", padx=2
        )
        ttk.Button(map_bar, text="清除軌跡", command=self._clear_trail).pack(side="left", padx=2)

        self.route_canvas = tk.Canvas(
            left,
            bg=VIEWPORT_DARK_BG,
            highlightthickness=0,
            bd=0,
            width=560,
            height=440,
        )
        self.route_canvas.grid(row=1, column=0, sticky="nsew")
        self.route_canvas.bind("<Button-1>", self._on_canvas_click)
        self.route_canvas.bind("<ButtonPress-3>", self._on_pan_start)
        self.route_canvas.bind("<B3-Motion>", self._on_pan_move)
        self.route_canvas.bind("<ButtonRelease-3>", self._on_pan_end)
        self.route_canvas.bind("<ButtonPress-2>", self._on_pan_start)
        self.route_canvas.bind("<B2-Motion>", self._on_pan_move)
        self.route_canvas.bind("<ButtonRelease-2>", self._on_pan_end)
        self.route_canvas.bind("<Button-4>", lambda _e: self._adjust_zoom(+1))
        self.route_canvas.bind("<Button-5>", lambda _e: self._adjust_zoom(-1))
        self.route_canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.route_canvas.bind("<Motion>", self._on_canvas_motion)
        self.route_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())

        canvas_foot = ttk.Frame(left)
        canvas_foot.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(canvas_foot, textvariable=self.cursor_gps_var, font=FONT_SMALL).pack(side="left")
        ttk.Label(
            canvas_foot,
            text="綠=飛控軌跡  青=Spline  黃+=虛擬目標  橘圈=圍欄",
            font=FONT_SMALL,
        ).pack(side="right")

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        wp_frame = ttk.LabelFrame(right, text="AP_Mission 航點列表", padding=6)
        wp_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        wp_frame.rowconfigure(0, weight=1)
        wp_frame.columnconfigure(0, weight=1)

        cols = ("idx", "cmd", "lat", "lon", "alt", "hold", "extra", "handoff")
        self.waypoint_tree = ttk.Treeview(wp_frame, columns=cols, show="headings", height=7)
        for key, heading, width in (
            ("idx", "#", 32),
            ("cmd", "指令", 100),
            ("lat", "緯度", 88),
            ("lon", "經度", 92),
            ("alt", "氣壓高m", 56),
            ("hold", "停留s", 46),
            ("extra", "航向/速", 56),
            ("handoff", "切建圖", 54),
        ):
            self.waypoint_tree.heading(key, text=heading)
            self.waypoint_tree.column(key, width=width, anchor="center")
        self.waypoint_tree.grid(row=0, column=0, sticky="nsew")
        self.waypoint_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        wp_scroll = ttk.Scrollbar(wp_frame, orient="vertical", command=self.waypoint_tree.yview)
        wp_scroll.grid(row=0, column=1, sticky="ns")
        self.waypoint_tree.configure(yscrollcommand=wp_scroll.set)

        ed = ttk.Frame(wp_frame)
        ed.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Label(ed, text="指令").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            ed, textvariable=self.cmd_var, values=_COMMAND_NAMES, state="readonly", width=16
        ).grid(row=0, column=1, columnspan=2, sticky="ew", padx=3, pady=2)
        ttk.Label(ed, text="氣壓高(m)").grid(row=0, column=3, sticky="w")
        ttk.Entry(ed, width=7, textvariable=self.alt_var).grid(row=0, column=4, sticky="ew", padx=3)

        ttk.Label(ed, text="緯度").grid(row=1, column=0, sticky="w")
        ttk.Entry(ed, width=12, textvariable=self.lat_var).grid(
            row=1, column=1, sticky="ew", padx=3, pady=2
        )
        ttk.Label(ed, text="經度").grid(row=1, column=2, sticky="w")
        ttk.Entry(ed, width=12, textvariable=self.lon_var).grid(
            row=1, column=3, columnspan=2, sticky="ew", padx=3
        )

        ttk.Label(ed, text="停留(s)").grid(row=2, column=0, sticky="w")
        ttk.Entry(ed, width=7, textvariable=self.hold_var).grid(
            row=2, column=1, sticky="ew", padx=3, pady=2
        )
        ttk.Label(ed, text="航向°/速").grid(row=2, column=2, sticky="w")
        ttk.Entry(ed, width=7, textvariable=self.yaw_var).grid(
            row=2, column=3, columnspan=2, sticky="ew", padx=3
        )
        self.switch_to_map_check = ttk.Checkbutton(
            ed, text="到點自動切至建圖視覺導航", variable=self.switch_to_map_var
        )
        self.switch_to_map_check.grid(row=3, column=0, columnspan=5, sticky="w", pady=(2, 0))

        wp_btns = ttk.Frame(wp_frame)
        wp_btns.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(wp_btns, text="新增", command=self.add_waypoint_from_form).pack(
            side="left", padx=2
        )
        ttk.Button(wp_btns, text="更新", command=self.update_selected_waypoint).pack(
            side="left", padx=2
        )
        ttk.Button(wp_btns, text="上移", command=lambda: self.move_selected(-1)).pack(
            side="left", padx=2
        )
        ttk.Button(wp_btns, text="下移", command=lambda: self.move_selected(1)).pack(
            side="left", padx=2
        )
        ttk.Button(wp_btns, text="刪除", command=self.delete_selected).pack(side="left", padx=2)
        ttk.Button(wp_btns, text="清空", command=self.clear_waypoints).pack(side="left", padx=2)

        io_btns = ttk.Frame(wp_frame)
        io_btns.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(io_btns, text="匯入 WPL/JSON", command=self.import_mission_dialog).pack(
            side="left", padx=2
        )
        ttk.Button(io_btns, text="匯出 WPL/JSON", command=self.export_mission_dialog).pack(
            side="left", padx=2
        )

        sv = ttk.LabelFrame(right, text="區域掃描航線產生器 (Survey Grid)", padding=6)
        sv.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(sv, text="寬m").grid(row=0, column=0)
        ttk.Entry(sv, width=5, textvariable=self.survey_width_var).grid(row=0, column=1, padx=2)
        ttk.Label(sv, text="長m").grid(row=0, column=2)
        ttk.Entry(sv, width=5, textvariable=self.survey_length_var).grid(row=0, column=3, padx=2)
        ttk.Label(sv, text="間距m").grid(row=0, column=4)
        ttk.Entry(sv, width=5, textvariable=self.survey_spacing_var).grid(row=0, column=5, padx=2)
        ttk.Label(sv, text="氣壓高m").grid(row=1, column=0, pady=(4, 0))
        ttk.Entry(sv, width=5, textvariable=self.survey_alt_var).grid(
            row=1, column=1, padx=2, pady=(4, 0)
        )
        ttk.Label(sv, text="方向°").grid(row=1, column=2, pady=(4, 0))
        ttk.Entry(sv, width=5, textvariable=self.survey_heading_var).grid(
            row=1, column=3, padx=2, pady=(4, 0)
        )
        ttk.Checkbutton(sv, text="Spline平滑", variable=self.survey_spline_var).grid(
            row=1, column=4, columnspan=2, pady=(4, 0)
        )
        ttk.Button(sv, text="產生掃描網格", command=self.generate_survey_from_ui).grid(
            row=0, column=6, rowspan=2, padx=(6, 0), sticky="ns"
        )

        pr = ttk.LabelFrame(right, text="ArduPilot AC_WPNav / S-Curve / 圍欄參數", padding=6)
        pr.grid(row=2, column=0, sticky="ew")
        ttk.Label(pr, text="巡航m/s").grid(row=0, column=0, sticky="w")
        ttk.Entry(pr, width=5, textvariable=self.speed_var).grid(row=0, column=1, padx=2)
        ttk.Label(pr, text="加速m/s²").grid(row=0, column=2, sticky="w")
        ttk.Entry(pr, width=5, textvariable=self.accel_var).grid(row=0, column=3, padx=2)
        ttk.Label(pr, text="Jerk").grid(row=0, column=4, sticky="w")
        ttk.Entry(pr, width=5, textvariable=self.jerk_var).grid(row=0, column=5, padx=2)

        ttk.Label(pr, text="半徑m").grid(row=1, column=0, sticky="w", pady=(3, 0))
        ttk.Entry(pr, width=5, textvariable=self.radius_var).grid(
            row=1, column=1, padx=2, pady=(3, 0)
        )
        ttk.Label(pr, text="圍欄半徑").grid(row=1, column=2, sticky="w", pady=(3, 0))
        ttk.Entry(pr, width=5, textvariable=self.fence_radius_var).grid(
            row=1, column=3, padx=2, pady=(3, 0)
        )
        ttk.Label(pr, text="限高m").grid(row=1, column=4, sticky="w", pady=(3, 0))
        ttk.Entry(pr, width=5, textvariable=self.fence_alt_var).grid(
            row=1, column=5, padx=2, pady=(3, 0)
        )

        ttk.Label(pr, text="RTL高m").grid(row=2, column=0, sticky="w", pady=(3, 0))
        ttk.Entry(pr, width=5, textvariable=self.rtl_alt_var).grid(
            row=2, column=1, padx=2, pady=(3, 0)
        )
        ttk.Label(pr, text="力道%").grid(row=2, column=2, sticky="w", pady=(3, 0))
        ttk.Entry(pr, width=5, textvariable=self.authority_var).grid(
            row=2, column=3, padx=2, pady=(3, 0)
        )
        ttk.Label(pr, text="WP_YAW").grid(row=2, column=4, sticky="w", pady=(3, 0))
        ttk.Combobox(
            pr,
            textvariable=self.yaw_behavior_var,
            values=_YAW_BEHAVIOR_LABELS,
            state="readonly",
            width=18,
        ).grid(row=2, column=5, sticky="ew", padx=2, pady=(3, 0))

        bottom = ttk.Frame(self, padding=(10, 6))
        bottom.pack(fill="x")
        self.start_gps_flight_button = ttk.Button(
            bottom, text="開始 GPS 自動飛行", command=self.start_gps_mission
        )
        self.start_gps_flight_button.pack(side="left", padx=(0, 6))
        self.stop_gps_flight_button = ttk.Button(
            bottom, text="停止並懸停", command=self.stop_gps_mission
        )
        self.stop_gps_flight_button.pack(side="left", padx=6)
        self.switch_to_map_button = ttk.Button(
            bottom, text="切至建圖視覺導航", command=self.switch_to_map_mode
        )
        self.switch_to_map_button.pack(side="left", padx=6)
        self.rtl_button = ttk.Button(
            bottom, text="一鍵返航 (RTL)", command=self.start_rtl_mission
        )
        self.rtl_button.pack(side="left", padx=6)
        tk.Label(
            bottom,
            textvariable=self.mission_status_var,
            font=FONT_SMALL_BOLD,
            anchor="w",
        ).pack(side="left", fill="x", expand=True, padx=(10, 0))

    # ------------------------------------------------------- Web Mercator map
    def _effective_zoom(self) -> int:
        provider = TILE_PROVIDERS.get(self._active_provider_key(), TILE_PROVIDERS["nlsc_photo_mix"])
        return max(provider.min_zoom, min(provider.max_zoom, int(self._map_zoom)))

    def _lat_lon_to_canvas(self, lat: float, lon: float) -> tuple[float, float]:
        w, h = self._last_canvas_size
        z = self._effective_zoom()
        cwx, cwy = lat_lon_to_world_px(self._map_center_lat, self._map_center_lon, z)
        wx, wy = lat_lon_to_world_px(lat, lon, z)
        return (w * 0.5 + (wx - cwx), h * 0.5 + (wy - cwy))

    def _canvas_to_lat_lon(self, x: float, y: float) -> tuple[float, float]:
        w, h = self._last_canvas_size
        z = self._effective_zoom()
        cwx, cwy = lat_lon_to_world_px(self._map_center_lat, self._map_center_lon, z)
        return world_px_to_lat_lon(cwx + (x - w * 0.5), cwy + (y - h * 0.5), z)

    def _ned_to_canvas(self, north_m: float, east_m: float) -> tuple[float, float]:
        home_lat, home_lon, home_alt = self._home_tuple()
        lat, lon, _ = ned_to_llh(home_lat, home_lon, home_alt, north_m, east_m, 0.0)
        return self._lat_lon_to_canvas(lat, lon)

    def _on_provider_changed(self) -> None:
        self._map_zoom = self._effective_zoom()
        self._redraw_canvas()

    def _adjust_zoom(self, delta: int) -> None:
        provider = TILE_PROVIDERS.get(self._active_provider_key(), TILE_PROVIDERS["nlsc_photo_mix"])
        self._map_zoom = max(provider.min_zoom, min(provider.max_zoom, self._map_zoom + int(delta)))
        self._redraw_canvas()

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        delta = 1 if getattr(event, "delta", 0) > 0 else -1
        self._adjust_zoom(delta)

    def _on_pan_start(self, event: tk.Event) -> None:
        self._drag_anchor = (int(event.x), int(event.y), self._map_center_lat, self._map_center_lon)

    def _on_pan_move(self, event: tk.Event) -> None:
        if self._drag_anchor is None:
            return
        x0, y0, lat0, lon0 = self._drag_anchor
        z = self._effective_zoom()
        cwx, cwy = lat_lon_to_world_px(lat0, lon0, z)
        self._map_center_lat, self._map_center_lon = world_px_to_lat_lon(
            cwx - (int(event.x) - x0),
            cwy - (int(event.y) - y0),
            z,
        )
        self._redraw_canvas()

    def _on_pan_end(self, _event: tk.Event) -> None:
        self._drag_anchor = None

    def _on_canvas_motion(self, event: tk.Event) -> None:
        lat, lon = self._canvas_to_lat_lon(float(event.x), float(event.y))
        home_lat, home_lon, _ = self._home_tuple()
        dist = haversine_distance_m(home_lat, home_lon, lat, lon)
        self.cursor_gps_var.set(
            f"游標 GPS：{lat:.6f}, {lon:.6f} | 距 Home {dist:.1f}m | Z{self._effective_zoom()}"
        )

    def center_map_on_home(self) -> None:
        home_lat, home_lon, home_alt = self._home_tuple()
        self._map_center_lat = home_lat
        self._map_center_lon = home_lon
        gps_m = self.app._gps()
        if hasattr(gps_m, "plant"):
            gps_m.plant.set_home(home_lat, home_lon, home_alt)
        self._refresh_table_and_canvas()

    def center_map_on_drone(self) -> None:
        fix = read_gps_fix(self.app.current_state)
        if fix.has_fix and fix.latitude_deg is not None and fix.longitude_deg is not None:
            self._map_center_lat = float(fix.latitude_deg)
            self._map_center_lon = float(fix.longitude_deg)
            self._redraw_canvas()
        else:
            self.center_map_on_home()

    def prefetch_visible_tiles(self) -> None:
        pkey = self._active_provider_key()
        if pkey == "none":
            return
        z = self._effective_zoom()
        params = self._read_params_from_ui()
        radius_m = max(120.0, params.fence_radius_m * 1.2)
        levels = sorted({max(10, z - 1), z, min(19, z + 1)})
        count = self.tile_manager.prefetch_region(
            pkey, self._map_center_lat, self._map_center_lon, levels, radius_m
        )
        self.app.write_log(f"衛星圖磚離線預載：已排入 {count} 張圖磚（Z{levels[0]}~Z{levels[-1]}）")

    # ------------------------------------------------------------- Waypoint ops
    def _build_item_from_form(self) -> WaypointItem | None:
        try:
            cmd = MissionCommand[self.cmd_var.get().strip().upper()]
            lat = float(self.lat_var.get())
            lon = float(self.lon_var.get())
            alt = float(self.alt_var.get())
            hold = max(0.0, float(self.hold_var.get() or 0.0))
            extra_raw = self.yaw_var.get().strip()
            extra = float(extra_raw) if extra_raw else None
        except (KeyError, ValueError):
            messagebox.showerror("航點格式錯誤", "請確認經緯度、高度、停留與數值格式正確。", parent=self)
            return None
        if cmd is MissionCommand.DO_CHANGE_SPEED:
            spd = extra if (extra is not None and extra > 0) else 2.0
            return WaypointItem(
                command=cmd,
                latitude_deg=0.0,
                longitude_deg=0.0,
                altitude_m=0.0,
                speed_mps=spd,
                label=f"SPD {spd:.1f}",
            )
        return WaypointItem(
            command=cmd,
            latitude_deg=lat,
            longitude_deg=lon,
            altitude_m=alt,
            hold_time_s=hold,
            yaw_deg=extra,
            switch_to_map_localization=(
                bool(self.switch_to_map_var.get())
                and cmd in {MissionCommand.WAYPOINT, MissionCommand.SPLINE_WAYPOINT, MissionCommand.LOITER_TIME}
            ),
        )

    def add_waypoint_from_form(self) -> None:
        item = self._build_item_from_form()
        if item is None:
            return
        self.plan.items.append(item)
        self._refresh_table_and_canvas()

    def add_waypoint_at_canvas_xy(self, x: float, y: float) -> WaypointItem:
        """Convert canvas pixel (x, y) on the satellite map to WGS84 GPS and append a waypoint."""
        lat, lon = self._canvas_to_lat_lon(x, y)
        try:
            alt = float(self.alt_var.get() or 12.0)
        except ValueError:
            alt = 12.0
        try:
            cmd = MissionCommand[self.cmd_var.get().strip().upper()]
        except KeyError:
            cmd = MissionCommand.WAYPOINT
        if cmd in {MissionCommand.DO_CHANGE_SPEED, MissionCommand.RTL, MissionCommand.LAND}:
            cmd = MissionCommand.WAYPOINT
        item = WaypointItem(
            command=cmd,
            latitude_deg=lat,
            longitude_deg=lon,
            altitude_m=alt,
            switch_to_map_localization=bool(self.switch_to_map_var.get()),
        )
        self.plan.items.append(item)
        self.lat_var.set(f"{lat:.6f}")
        self.lon_var.set(f"{lon:.6f}")
        self._refresh_table_and_canvas()
        return item

    def _on_canvas_click(self, event: tk.Event) -> None:
        self.add_waypoint_at_canvas_xy(float(event.x), float(event.y))

    def _selected_index(self) -> int | None:
        sel = self.waypoint_tree.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except ValueError:
            return None

    def _on_tree_select(self, _event: Any = None) -> None:
        idx = self._selected_index()
        if idx is None or not (0 <= idx < len(self.plan.items)):
            return
        it = self.plan.items[idx]
        self.cmd_var.set(it.command.name)
        self.lat_var.set(f"{it.latitude_deg:.6f}")
        self.lon_var.set(f"{it.longitude_deg:.6f}")
        self.alt_var.set(f"{it.altitude_m:.1f}")
        self.hold_var.set(f"{it.hold_time_s:.1f}")
        if it.command is MissionCommand.DO_CHANGE_SPEED:
            self.yaw_var.set("" if it.speed_mps is None else f"{it.speed_mps:.1f}")
        else:
            self.yaw_var.set("" if it.yaw_deg is None else f"{it.yaw_deg:.1f}")
        self.switch_to_map_var.set(bool(it.switch_to_map_localization))

    def update_selected_waypoint(self) -> None:
        idx = self._selected_index()
        if idx is None or not (0 <= idx < len(self.plan.items)):
            return
        item = self._build_item_from_form()
        if item is None:
            return
        self.plan.items[idx] = item
        self._refresh_table_and_canvas()

    def move_selected(self, delta: int) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        nxt = idx + delta
        if not (0 <= nxt < len(self.plan.items)):
            return
        self.plan.items[idx], self.plan.items[nxt] = self.plan.items[nxt], self.plan.items[idx]
        self._refresh_table_and_canvas()
        self.waypoint_tree.selection_set(str(nxt))

    def delete_selected(self) -> None:
        idx = self._selected_index()
        if idx is None or not (0 <= idx < len(self.plan.items)):
            return
        self.plan.items.pop(idx)
        self._refresh_table_and_canvas()

    def clear_waypoints(self) -> None:
        self.plan.items.clear()
        self._refresh_table_and_canvas()

    def generate_survey_from_ui(self) -> None:
        try:
            w = float(self.survey_width_var.get())
            length = float(self.survey_length_var.get())
            spacing = float(self.survey_spacing_var.get())
            alt = float(self.survey_alt_var.get())
            hdg = float(self.survey_heading_var.get() or 0.0)
        except ValueError:
            messagebox.showerror("掃描參數錯誤", "請輸入有效的掃描寬度、長度、間距與高度。", parent=self)
            return
        home_lat, home_lon, _ = self._home_tuple()
        self.plan = generate_survey_grid(
            home_lat,
            home_lon,
            width_m=w,
            length_m=length,
            lane_spacing_m=spacing,
            altitude_m=alt,
            heading_deg=hdg,
            spline_turns=bool(self.survey_spline_var.get()),
            add_rtl=True,
        )
        self._refresh_table_and_canvas()

    def import_mission_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self,
            title="匯入航點任務",
            filetypes=[("Waypoints / JSON", "*.waypoints *.mavlink *.txt *.json"), ("All", "*.*")],
        )
        if not path_str:
            return
        path = Path(path_str)
        try:
            raw = path.read_text(encoding="utf-8")
            if path.suffix.lower() == ".json":
                loaded = MissionPlan.from_json_dict(json.loads(raw))
            else:
                loaded = MissionPlan.from_qgc_wpl(raw)
        except Exception as exc:
            messagebox.showerror("匯入失敗", str(exc), parent=self)
            return
        self.plan = loaded
        if loaded.home is not None:
            self.home_lat_var.set(f"{loaded.home[0]:.6f}")
            self.home_lon_var.set(f"{loaded.home[1]:.6f}")
            self.home_alt_var.set(f"{loaded.home[2]:.1f}")
            self._map_center_lat = loaded.home[0]
            self._map_center_lon = loaded.home[1]
        self._refresh_table_and_canvas()

    def export_mission_dialog(self) -> None:
        path_str = filedialog.asksaveasfilename(
            parent=self,
            title="匯出航點任務",
            defaultextension=".waypoints",
            filetypes=[("QGC Waypoints", "*.waypoints"), ("JSON Mission", "*.json")],
        )
        if not path_str:
            return
        path = Path(path_str)
        home_lat, home_lon, home_alt = self._home_tuple()
        if path.suffix.lower() == ".json":
            self.plan.home = (home_lat, home_lon, home_alt)
            path.write_text(
                json.dumps(self.plan.to_json_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        else:
            path.write_text(self.plan.to_qgc_wpl(home_lat, home_lon, home_alt), encoding="utf-8")

    # --------------------------------------------------------- Live GPS & actions
    def set_current_as_home(self) -> None:
        fix = read_gps_fix(self.app.current_state)
        if not fix.valid_coordinates or fix.latitude_deg is None or fix.longitude_deg is None:
            messagebox.showwarning("無有效 GPS", "目前尚未取得有效 GPS 經緯度，無法設為 Home。", parent=self)
            return
        alt = 0.0 if fix.altitude_amsl_m is None else float(fix.altitude_amsl_m)
        self._placeholder_home = None
        self.home_lat_var.set(f"{fix.latitude_deg:.6f}")
        self.home_lon_var.set(f"{fix.longitude_deg:.6f}")
        self.home_alt_var.set(f"{alt:.1f}")
        self._map_center_lat = float(fix.latitude_deg)
        self._map_center_lon = float(fix.longitude_deg)
        gps_m = self.app._gps()
        if hasattr(gps_m, "plant"):
            gps_m.plant.set_home(fix.latitude_deg, fix.longitude_deg, alt)
        self._refresh_table_and_canvas()

    def record_current_gps_as_waypoint(self) -> None:
        fix = read_gps_fix(self.app.current_state)
        if not fix.valid_coordinates or fix.latitude_deg is None or fix.longitude_deg is None:
            messagebox.showwarning("無有效 GPS", "目前尚未取得有效 GPS 經緯度。", parent=self)
            return
        baro_alt = fix.effective_baro_altitude_m
        if baro_alt is None:
            messagebox.showwarning("無氣壓計高度", "目前尚未讀回機體氣壓計高度。", parent=self)
            return
        rel_alt = max(2.0, float(baro_alt))
        item = WaypointItem(
            command=MissionCommand.WAYPOINT,
            latitude_deg=float(fix.latitude_deg),
            longitude_deg=float(fix.longitude_deg),
            altitude_m=rel_alt,
            label="GPS-Mark",
        )
        self.plan.items.append(item)
        self._refresh_table_and_canvas()

    def _default_gps_track_dir(self) -> Path:
        session_dir = getattr(getattr(self.app, "session_logs", None), "directory", None)
        if session_dir:
            return Path(session_dir) / "gps_tracks"
        return Path(__file__).resolve().parents[2] / "outputs" / "flight_logs" / "gps_tracks"

    def toggle_csv_recording(self) -> None:
        if self.recorder.active:
            path = self.recorder.csv_path
            count = self.recorder.count
            self.recorder.stop()
            self.record_btn_var.set("開始 GPS CSV 紀錄")
            self.app.write_log(f"已停止 GPS 紀錄（{count} 筆）：{path}")
            return
        out_path = self._default_gps_track_dir() / f"anafi_gps_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.recorder.start(csv_path=out_path)
        self.record_btn_var.set("停止 GPS CSV 紀錄")
        self.app.write_log(f"開始即時 GPS CSV 紀錄：{out_path}")

    def start_gps_mission(self) -> None:
        params = self._read_params_from_ui()
        home = self._home_tuple()
        pct = self._authority_pct()
        self.app.start_gps_mission(self.plan, params, home=home, authority_pct=pct)
        self.refresh_live_state()

    def stop_gps_mission(self) -> None:
        self.app._cancel_gps_mission("operator_stop")
        self.refresh_live_state()

    def switch_to_map_mode(self) -> None:
        self.app.switch_to_map_localization()
        self.refresh_live_state()

    def start_rtl_mission(self) -> None:
        params = self._read_params_from_ui()
        home = self._home_tuple()
        pct = self._authority_pct()
        self.app.start_gps_rtl(params, home=home, authority_pct=pct)
        self.refresh_live_state()

    # ------------------------------------------------------------ Rendering
    def _clear_trail(self) -> None:
        gps_m = self.app._gps()
        if hasattr(gps_m, "trail_ned"):
            gps_m.trail_ned.clear()
        self._redraw_canvas()

    def _refresh_table_and_canvas(self) -> None:
        for row_id in self.waypoint_tree.get_children():
            self.waypoint_tree.delete(row_id)
        for idx, it in enumerate(self.plan.items):
            extra = (
                f"{it.speed_mps:.1f}m/s"
                if it.command is MissionCommand.DO_CHANGE_SPEED and it.speed_mps is not None
                else ("—" if it.yaw_deg is None else f"{it.yaw_deg:.0f}°")
            )
            self.waypoint_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    idx + 1,
                    it.command.name,
                    f"{it.latitude_deg:.6f}",
                    f"{it.longitude_deg:.6f}",
                    f"{it.altitude_m:.1f}",
                    f"{it.hold_time_s:.1f}",
                    extra,
                    "建圖" if it.switch_to_map_localization else "-",
                ),
            )
        home_lat, home_lon, _ = self._home_tuple()
        params = self._read_params_from_ui()
        summary = self.plan.summary(home_lat, home_lon, params.wpnav_speed_mps)
        errors = self.plan.validate(home_lat, home_lon, params)
        err_note = "" if not errors else f" | ⚠ {errors[0]}"
        self.summary_var.set(
            f"航線：{summary['waypoint_count']} 點 | 總長 {summary['total_2d_m']:.1f}m | "
            f"最遠 {summary['max_home_distance_m']:.1f}m | 預估 {summary['estimated_duration_s']:.0f}s{err_note}"
        )
        self._redraw_canvas()

    def _draw_planned_route_overlay(
        self,
        c: tk.Canvas,
        home_xy: tuple[float, float],
        home_llh: tuple[float, float, float],
        params: NavParams,
        m_per_px: float,
    ) -> None:
        if not self.plan.items:
            return
        hx, hy = home_xy
        nav_preview = WaypointNavigator(self.plan, home_llh[0], home_llh[1], home_llh[2], params)
        preview_pts = nav_preview.sample_preview_path_ned()
        if len(preview_pts) >= 2:
            flat_coords: list[float] = []
            for pn, pe, _ in preview_pts:
                px, py = self._ned_to_canvas(pn, pe)
                flat_coords.extend((px, py))
            c.create_line(*flat_coords, fill="#08090b", width=4)
            c.create_line(*flat_coords, fill="#22d3ee", width=2)

        leg_coords: list[float] = [hx, hy]
        for idx, it in enumerate(self.plan.items, start=1):
            if not it.is_navigation:
                continue
            wx, wy = (
                (hx, hy)
                if it.command is MissionCommand.RTL
                else self._lat_lon_to_canvas(it.latitude_deg, it.longitude_deg)
            )
            leg_coords.extend((wx, wy))
            acc_px = (it.accept_radius_m or params.wpnav_radius_m) / m_per_px
            c.create_oval(
                wx - acc_px, wy - acc_px, wx + acc_px, wy + acc_px,
                outline="#bae6fd", dash=(3, 3), width=1,
            )
            if it.switch_to_map_localization:
                fill_col = "#f59e0b"
                wp_label = f"#{idx}[建圖]"
            elif it.command is MissionCommand.SPLINE_WAYPOINT:
                fill_col = "#c084fc"
                wp_label = f"#{idx}"
            else:
                fill_col = "#38bdf8"
                wp_label = f"#{idx}"
            c.create_oval(wx - 7, wy - 7, wx + 7, wy + 7, fill=fill_col, outline="#ffffff", width=2)
            c.create_text(wx + 14, wy - 11, text=wp_label, fill="#08090b", font=FONT_SMALL_BOLD)
            c.create_text(wx + 13, wy - 12, text=wp_label, fill="#f8fafc", font=FONT_SMALL_BOLD)
        if len(leg_coords) >= 4:
            c.create_line(*leg_coords, fill="#60a5fa", dash=(4, 4), width=1)

    def _draw_live_flight_overlay(
        self, c: tk.Canvas, home_xy: tuple[float, float]
    ) -> None:
        hx, hy = home_xy
        c.create_rectangle(hx - 7, hy - 7, hx + 7, hy + 7, fill="#22c55e", outline="#ffffff", width=2)
        c.create_text(hx + 14, hy + 11, text="H", fill="#08090b", font=FONT_SMALL_BOLD)
        c.create_text(hx + 13, hy + 10, text="H", fill="#4ade80", font=FONT_SMALL_BOLD)

        gps_m = self.app._gps()
        trail = getattr(gps_m, "trail_ned", [])
        if len(trail) >= 2:
            t_coords: list[float] = []
            for tn, te, _ in trail[-400:]:
                tx, ty = self._ned_to_canvas(tn, te)
                t_coords.extend((tx, ty))
            c.create_line(*t_coords, fill="#08090b", width=4)
            c.create_line(*t_coords, fill="#84cc16", width=2)

        nav_out = getattr(gps_m, "last_output", None)
        if getattr(gps_m, "active", False) and nav_out is not None:
            tx, ty = self._ned_to_canvas(nav_out.target_ned[0], nav_out.target_ned[1])
            c.create_line(tx - 8, ty, tx + 8, ty, fill="#facc15", width=2)
            c.create_line(tx, ty - 8, tx, ty + 8, fill="#facc15", width=2)

        fix = read_gps_fix(self.app.current_state)
        if fix.has_fix and fix.latitude_deg is not None and fix.longitude_deg is not None:
            dx, dy = self._lat_lon_to_canvas(fix.latitude_deg, fix.longitude_deg)
            yaw = 0.0 if fix.yaw_rad is None else fix.yaw_rad
            ax = dx + 18.0 * math.sin(yaw)
            ay = dy - 18.0 * math.cos(yaw)
            c.create_oval(dx - 7, dy - 7, dx + 7, dy + 7, fill="#f97316", outline="#ffffff", width=2)
            c.create_line(dx, dy, ax, ay, fill="#fde047", width=3, arrow=tk.LAST)

    def _draw_scale_and_tile_pill(
        self,
        c: tk.Canvas,
        size: tuple[int, int],
        zoom: int,
        m_per_px: float,
        pkey: str,
        loaded_tiles: int,
        total_tiles: int,
    ) -> None:
        w, h = size
        scale_m = 20 if m_per_px < 0.8 else (50 if m_per_px < 2.0 else 100)
        bar_px = scale_m / m_per_px
        bx0, by0 = 14, h - 18
        c.create_rectangle(
            bx0 - 6, by0 - 18, bx0 + bar_px + 10, by0 + 10, fill="#08090b", outline="#334155"
        )
        c.create_line(bx0, by0, bx0 + bar_px, by0, fill="#f8fafc", width=3)
        c.create_line(bx0, by0 - 5, bx0, by0 + 3, fill="#f8fafc", width=2)
        c.create_line(bx0 + bar_px, by0 - 5, bx0 + bar_px, by0 + 3, fill="#f8fafc", width=2)
        c.create_text(
            bx0 + bar_px * 0.5, by0 - 9, text=f"{scale_m} m", fill="#f8fafc", font=FONT_SMALL_BOLD
        )

        if pkey == "none":
            tile_txt = f"Z{zoom} | 無底圖"
        elif self.tile_manager.network_blocked:
            tile_txt = f"Z{zoom} | {pkey} | 離線快取 {loaded_tiles}/{total_tiles}"
        else:
            tile_txt = f"Z{zoom} | {pkey} | 圖磚 {loaded_tiles}/{total_tiles}"
        c.create_rectangle(w - 250, 8, w - 8, 30, fill="#08090b", outline="#334155")
        c.create_text(w - 129, 19, text=tile_txt, fill="#e2e8f0", font=FONT_SMALL)

    def _redraw_canvas(self) -> None:
        c = self.route_canvas
        c.delete("all")
        w = max(200, c.winfo_width() if c.winfo_width() > 10 else 560)
        h = max(200, c.winfo_height() if c.winfo_height() > 10 else 440)
        self._last_canvas_size = (w, h)

        home_llh = self._home_tuple()
        params = self._read_params_from_ui()
        eff_r, _ = effective_fence_limits(self.app.backend, params)
        pkey = self._active_provider_key()
        z = self._effective_zoom()
        m_per_px = max(0.05, meters_per_pixel(self._map_center_lat, z))

        bg_img, loaded_tiles, total_tiles = self.tile_manager.compose_viewport(
            pkey, self._map_center_lat, self._map_center_lon, z, w, h
        )
        self._map_bg_photo = ImageTk.PhotoImage(bg_img, master=c)
        c.create_image(0, 0, image=self._map_bg_photo, anchor="nw")

        home_xy = self._lat_lon_to_canvas(home_llh[0], home_llh[1])
        r_px = eff_r / m_per_px
        c.create_oval(
            home_xy[0] - r_px, home_xy[1] - r_px, home_xy[0] + r_px, home_xy[1] + r_px,
            outline="#f97316", dash=(6, 4), width=2,
        )
        self._draw_planned_route_overlay(c, home_xy, home_llh, params, m_per_px)
        self._draw_live_flight_overlay(c, home_xy)
        self._draw_scale_and_tile_pill(c, (w, h), z, m_per_px, pkey, loaded_tiles, total_tiles)

    def refresh_live_state(self) -> None:
        self._replace_placeholder_home()
        fix = read_gps_fix(self.app.current_state)
        home_lat, home_lon, _ = self._home_tuple()
        if fix.has_fix and fix.latitude_deg is not None and fix.longitude_deg is not None:
            dist = haversine_distance_m(home_lat, home_lon, fix.latitude_deg, fix.longitude_deg)
            sats = "?" if fix.satellites is None else str(fix.satellites)
            baro_val = fix.effective_baro_altitude_m
            baro_alt = "?" if baro_val is None else f"{baro_val:.1f}m"
            amsl = "?" if fix.altitude_amsl_m is None else f"{fix.altitude_amsl_m:.1f}m"
            acc = "?" if fix.horizontal_accuracy_m is None else f"±{fix.horizontal_accuracy_m:.1f}m"
            spd = "?" if fix.ground_speed_mps is None else f"{fix.ground_speed_mps:.1f}m/s"
            hdg = "?" if fix.yaw_rad is None else f"{wrap_360(math.degrees(fix.yaw_rad)):.0f}°"
            self.telemetry_var.set(
                f"GPS FIX ({sats} 顆) | {fix.latitude_deg:.6f}, {fix.longitude_deg:.6f} | "
                f"氣壓高度 {baro_alt} (GPS海拔 {amsl}) | 精度 {acc} | 地速 {spd} | 航向 {hdg} | 距 Home {dist:.1f}m"
            )
            self.telemetry_label.configure(bg=STATE_GOOD)
            if self.recorder.active:
                self.recorder.record(fix)
        else:
            self.telemetry_var.set("GPS 未定位 / 等待讀回（僅固定後可執行 GPS 自動飛行）")
            self.telemetry_label.configure(bg=STATE_WARNING)

        gps_m = self.app._gps()
        nav_out = getattr(gps_m, "last_output", None)
        gps_ctrl = getattr(self.app, "_gps_controller", None)
        is_map_auto = getattr(self.app, "_integrated_auto_active", None)
        if gps_ctrl is not None and gps_ctrl.pending_pc_handoff:
            self.mission_status_var.set("導航狀態：正在切換至電腦控制…")
        elif callable(is_map_auto) and is_map_auto():
            self.mission_status_var.set(
                "導航狀態：建圖視覺導航執行中（可隨時按「開始 GPS 自動飛行」接手｜動搖桿立即切回手動）"
            )
        elif getattr(gps_m, "active", False) and nav_out is not None:
            self.mission_status_var.set(f"導航狀態：{nav_out.status_text}")
        else:
            self.mission_status_var.set(f"導航狀態：{getattr(gps_m, 'reason', 'idle')}")
        self._redraw_canvas()

    def close(self) -> None:
        if self._tile_poll_after_id is not None:
            try:
                self.after_cancel(self._tile_poll_after_id)
            except tk.TclError:
                pass
            self._tile_poll_after_id = None
        self.tile_manager.close()
        self.recorder.stop()
        if hasattr(self.app, "_on_gps_planner_closed"):
            self.app._on_gps_planner_closed(self)
        try:
            self.destroy()
        except tk.TclError:
            pass
