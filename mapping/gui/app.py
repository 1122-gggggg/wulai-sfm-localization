#!/usr/bin/env python3
"""無人機自動建圖巡航系統 - desktop application (GTK 3 via PyGObject; no browser, no network, no pip packages).

    ./gui.sh

操作只有兩條路，都在左邊分頁：
    建圖：     ① 加入影片 → ② 選擇相機 → ③ 命名並開始建圖
    巡航定位： ① 選已確認的地圖 → ② 選巡航影片 → ③ 開始巡航定位
右邊任務中心即時呈現白話進度、問題診斷、3D 互動檢查與巡航航跡。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterable
from pathlib import Path

import numpy as np

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, Gio, GLib, Gtk, Pango  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402

TITLE = "無人機自動建圖巡航系統"
STATUS = {"queued": "排隊中", "running": "執行中", "done": "完成", "failed": "失敗", "stopped": "已停止", "interrupted": "已中斷"}
STATUS_COLOR = {
    "queued": "#9a6700",
    "running": "#0969da",
    "done": "#1a7f37",
    "failed": "#cf222e",
    "stopped": "#9a6700",
    "interrupted": "#9a6700",
}
POSE_COLOR = {
    "RELOC_SEED": (63, 185, 80),
    "FAST_TRACK": (58, 160, 255),
    "VO_ONLY": (210, 153, 34),
    "DEAD_RECKON": (163, 113, 247),
}
POSE_NAME = {
    "RELOC_SEED": "精準重新定位",
    "FAST_TRACK": "穩定追蹤",
    "VO_ONLY": "視覺里程計推估",
    "DEAD_RECKON": "慣性短暫推算",
    "NO_POSE": "無定位資訊",
}
KIND_NAME = {"map": "建圖", "cruise": "巡航定位", "pack": "打包", "export": "交付匯出"}
FINAL = ("done", "failed", "stopped", "interrupted")
MAP_PICK_PROMPT = "選擇這台電腦上的建圖紀錄…"
TASK_FILTERS = (("all", "所有狀態"), ("active", "執行與排隊"), ("done", "已完成"), ("attention", "需處理"))

CSS = b"""
.workbench { background-color: #f3f6f7; }
.workbench-header { background-image: none; background-color: #143d44; color: #ffffff; padding: 2px 6px; }
.workbench-header label, .workbench-header image { color: #ffffff; }
.workbench-header button {
    background-image: none; background-color: #21545c; color: #ffffff;
    border-color: #3f737a; border-radius: 6px; text-shadow: none; box-shadow: none; padding: 4px 11px;
}
.workbench-header button:hover { background-color: #2c6a74; }
.workspace-heading { padding: 2px 0; }
.section-title, .task-title { font-size: 14pt; font-weight: bold; }
.section-icon { color: #16796b; background-color: rgba(22, 121, 107, 0.13); border-radius: 6px; padding: 6px; }
.workflow { border-radius: 8px; }
.workflow > header tabs tab { padding: 8px 14px; font-size: 10.5pt; }
.workflow > header tabs tab:checked { font-weight: bold; box-shadow: inset 0 -3px #16796b; color: #124d45; }
.task-list, .empty-panel { border: 1px solid #d5dfe1; border-radius: 8px; }
.empty-panel { background-color: #ffffff; padding: 18px; }
.empty-title { font-size: 15pt; font-weight: bold; color: #17343a; }
.flow-card { background-color: #f4f9f8; border: 1px solid #cce2dd; border-radius: 8px; padding: 10px 12px; }
.flow-step-num {
    background-color: #16796b; color: #ffffff; border-radius: 12px;
    padding: 1px 7px; font-weight: bold; font-size: 9.5pt;
}
.step-badge {
    background-color: #dce6e8; color: #244046; border-radius: 11px;
    padding: 1px 7px; font-weight: bold; font-size: 9.5pt;
}
.step-badge-done {
    background-color: #1a7f37; color: #ffffff; border-radius: 11px;
    padding: 1px 7px; font-weight: bold; font-size: 9.5pt;
}
.step { font-weight: bold; font-size: 10.5pt; color: #1b2f33; }
.step-done { font-weight: bold; font-size: 10.5pt; color: #146c2e; }
.hint { color: #52636a; font-size: 9.5pt; }
.ready { color: #0f5c2d; font-size: 10pt; font-weight: bold; }
.notready { color: #31454d; font-size: 10pt; }
.warn { font-size: 10pt; font-weight: bold; color: #b42318; }
.panel { background-color: #ffffff; border: 1px solid #d7e1e4; border-radius: 8px; }
.panel-padding { padding: 8px 11px; }
.phase { padding: 2px 0; font-weight: bold; font-size: 10.5pt; color: #143d44; }
.readiness { padding: 7px 10px; border-radius: 6px; border: 1px solid #d4e0e3; background-color: #f6f9fa; }
.readiness-ok { background-color: #e9f7ef; border-color: #8fd1a8; color: #0f5c2d; }
.readiness-warn { background-color: #fff8e6; border-color: #ead08a; color: #754c00; }
.readiness-err { background-color: #fdf0f0; border-color: #e8b4b8; color: #9c1f25; }
.banner-box { border-radius: 8px; padding: 8px 11px; border: 1px solid #d4e0e3; background-color: #f5f9fa; }
.banner-good { background-color: #eaf7ef; border-color: #93d3aa; }
.banner-warn { background-color: #fff8e6; border-color: #ebd08c; }
.banner-bad { background-color: #fdf1f1; border-color: #e8b4b8; }
.banner-info { background-color: #edf5fc; border-color: #b4d2ec; }
.banner-title { font-weight: bold; font-size: 10.5pt; }
.banner-good .banner-title { color: #115e2f; }
.banner-warn .banner-title { color: #7a4f00; }
.banner-bad .banner-title { color: #a11c24; }
.banner-info .banner-title { color: #134a78; }
.drop-wrap { border: 1px dashed #82a3ab; border-radius: 6px; background-color: #f8fbfc; padding: 2px; }
.drop-wrap treeview.view { background-color: transparent; }
.pill-btn { padding: 3px 9px; border-radius: 5px; font-size: 9.5pt; }
.stage-row-done { color: #1a7f37; font-weight: bold; }
.stage-row-active { color: #0b5cad; font-weight: bold; }
.stage-row-pending { color: #7b8a90; }
.diag-ok { color: #1a7f37; font-weight: bold; }
.diag-warn { color: #9a6700; font-weight: bold; }
.diag-fail { color: #cf222e; font-weight: bold; }
button.go:not(:disabled) {
    background-image: none; background-color: #136e61; border-color: #0f5b50;
    color: #ffffff; text-shadow: none; border-radius: 6px;
}
button.go:hover:not(:disabled) { background-color: #188576; }
button.go { font-weight: bold; font-size: 11pt; padding: 9px 18px; border-radius: 6px; }
treeview.view { -GtkTreeView-vertical-separator: 8; }
textview.log, textview.log text { background-color: #0d1117; color: #e6edf3; font-family: monospace; font-size: 9.5pt; }
"""


def css_label(text: str, *classes: str, wrap: bool = False) -> Gtk.Label:
    label = Gtk.Label(label=text, xalign=0)
    for cls in classes:
        label.get_style_context().add_class(cls)
    if wrap:
        label.set_line_wrap(True)
        label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_max_width_chars(48)
    return label


def workspace_heading(icon: str, title: str) -> Gtk.Box:
    header = Gtk.Box(spacing=9)
    header.get_style_context().add_class("workspace-heading")
    mark = Gtk.Image.new_from_icon_name(icon, Gtk.IconSize.BUTTON)
    mark.get_style_context().add_class("section-icon")
    header.pack_start(mark, False, False, 0)
    header.pack_start(css_label(title, "section-title"), False, False, 0)
    return header


def make_step_header(number: str, title: str) -> tuple[Gtk.Box, Gtk.Label, Gtk.Label]:
    row = Gtk.Box(spacing=7)
    badge = css_label(number, "step-badge")
    badge.set_valign(Gtk.Align.CENTER)
    label = css_label(title, "step")
    label.set_valign(Gtk.Align.CENTER)
    row.pack_start(badge, False, False, 0)
    row.pack_start(label, True, True, 0)
    return row, badge, label


def set_step_done(badge: Gtk.Label, label: Gtk.Label, number: str, title: str, done: bool) -> None:
    badge.set_text("✓" if done else number)
    bctx = badge.get_style_context()
    bctx.remove_class("step-badge" if done else "step-badge-done")
    bctx.add_class("step-badge-done" if done else "step-badge")
    label.set_text(title)
    lctx = label.get_style_context()
    lctx.remove_class("step" if done else "step-done")
    lctx.add_class("step-done" if done else "step")


def render_trajectory(points: list, width: int, height: int) -> GdkPixbuf.Pixbuf:
    """Render the X-Z trajectory directly into an RGB preview with start/end markers."""
    pixels = bytearray(bytes((13, 17, 23)) * (width * height))

    def put(x: int, y: int, color: tuple) -> None:
        if 0 <= x < width and 0 <= y < height:
            i = (y * width + x) * 3
            pixels[i:i + 3] = bytes(color)

    def disc(cx: int, cy: int, r: int, color: tuple) -> None:
        r2 = r * r
        for ox in range(-r, r + 1):
            for oy in range(-r, r + 1):
                if ox * ox + oy * oy <= r2:
                    put(cx + ox, cy + oy, color)

    def square(cx: int, cy: int, r: int, color: tuple) -> None:
        for ox in range(-r, r + 1):
            for oy in range(-r, r + 1):
                put(cx + ox, cy + oy, color)

    def line(x0: int, y0: int, x1: int, y1: int, color: tuple) -> None:
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx + dy
        while True:
            put(x0, y0, color)
            if x0 == x1 and y0 == y1:
                return
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    # Subtle reference grid
    grid = (25, 33, 44)
    for gx in range(width // 5, width, width // 5):
        for gy in range(0, height, 3):
            put(gx, gy, grid)
    for gy in range(height // 4, height, height // 4):
        for gx in range(0, width, 3):
            put(gx, gy, grid)

    xs, zs = [p[0][0] for p in points], [p[0][2] for p in points]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    margin = 22
    scale = min((width - 2 * margin) / max(x1 - x0, 1e-9), (height - 2 * margin) / max(z1 - z0, 1e-9))
    left = (width - (x1 - x0) * scale) / 2
    bottom = (height + (z1 - z0) * scale) / 2
    pts = [(int(left + (pos[0] - x0) * scale), int(bottom - (pos[2] - z0) * scale), state, segment)
           for pos, state, segment in points]
    for a, b in zip(pts, pts[1:]):
        if a[3] == b[3]:
            line(a[0], a[1], b[0], b[1], (76, 98, 122))
    for x, y, state, _ in pts:
        color = POSE_COLOR.get(state, (136, 136, 136))
        disc(x, y, 2, color)
    if pts:
        # Start marker (bright green ring) and End marker (bright orange-red square)
        sx, sy = pts[0][0], pts[0][1]
        ex, ey = pts[-1][0], pts[-1][1]
        disc(sx, sy, 6, (255, 255, 255))
        disc(sx, sy, 4, (34, 211, 102))
        square(ex, ey, 5, (255, 255, 255))
        square(ex, ey, 3, (248, 81, 73))
    return GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(bytes(pixels)), GdkPixbuf.Colorspace.RGB,
                                           False, 8, width, height, width * 3)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


VIEWER_HEIGHT = 270


class MapViewer:
    """Software-rendered RGB point cloud inspector (no GL needed).

    左鍵拖曳旋轉（或切換為移動模式），左鍵點兩下把旋轉中心換到點到的位置，
    右鍵拖曳平移，滾輪縮放。Renders into a Gtk.Image via numpy.
    """

    BG = (13, 17, 23)
    MARK = (255, 180, 0)

    def __init__(self, *, expand: bool = False) -> None:
        self.points = np.zeros((0, 3))
        self.colors = np.zeros((0, 3), dtype=np.uint8)
        self.total = 0
        self.center = np.zeros(3)
        self.initial_center = np.zeros(3)
        self.pan_x, self.pan_y = 0.0, 0.0
        self.yaw, self.pitch, self.dist = 0.7, 0.45, 10.0
        self.span = np.ones(3)
        self.fit_span = 1.0
        self.outlier_ratio = 0.0
        self.pan_mode = False
        self.point_size = 2
        self.expand = expand
        self.height = VIEWER_HEIGHT
        self.image = Gtk.Image()
        viewport = Gtk.Overlay()
        surface = Gtk.DrawingArea()
        surface.set_size_request(320, 200 if expand else VIEWER_HEIGHT)
        viewport.add(surface)
        viewport.add_overlay(self.image)
        viewport.set_overlay_pass_through(self.image, True)
        self.box = Gtk.EventBox()
        self.box.add(viewport)
        self.box.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.SCROLL_MASK)
        self.box.connect("button-press-event", self.on_press)
        self.box.connect("scroll-event", self.on_scroll)
        self.box.connect("size-allocate", self.on_allocate)
        self.rotate_gesture = Gtk.GestureDrag.new(self.box)
        self.rotate_gesture.set_button(1)
        self.rotate_gesture.connect("drag-begin", self.on_drag_begin)
        self.rotate_gesture.connect("drag-update", self.on_drag_update, False)
        self.rotate_gesture.connect("drag-end", self.on_drag_end)
        self.pan_gesture = Gtk.GestureDrag.new(self.box)
        self.pan_gesture.set_button(3)
        self.pan_gesture.connect("drag-begin", self.on_drag_begin)
        self.pan_gesture.connect("drag-update", self.on_drag_update, True)
        self.pan_gesture.connect("drag-end", self.on_drag_end)
        self._drag_last: dict = {}
        self.on_change = None

    def on_allocate(self, _widget, allocation) -> None:
        if self.expand:
            self.height = max(allocation.height, 200)
        pixbuf = self.image.get_pixbuf()
        if pixbuf is None or (pixbuf.get_width(), pixbuf.get_height()) != (max(allocation.width, 320), self.height):
            self.render()

    def set_cloud(self, cloud: jobs.CloudPreview) -> None:
        self.points, self.colors, self.total = cloud.points, cloud.colors, cloud.total
        self.initial_center = cloud.center
        self.span, self.fit_span, self.outlier_ratio = cloud.span, cloud.fit_span, cloud.outlier_ratio
        self.reset_view()

    def set_preset(self, preset: str) -> None:
        """Jump to a beginner-friendly camera angle: 'iso', 'top', or 'side'."""
        if not len(self.points):
            return
        self.center = getattr(self, "initial_center", self.center).copy()
        self.pan_x, self.pan_y = 0.0, 0.0
        self.dist = float(self.fit_span * 1.7)
        if preset == "top":
            self.yaw, self.pitch = 0.0, float(np.pi / 2.0)
        elif preset == "side":
            self.yaw, self.pitch = 0.0, 0.05
        else:
            self.yaw, self.pitch = 0.7, 0.45
        self.render()
        if self.on_change:
            self.on_change()

    def zoom_by(self, factor: float) -> None:
        """Zoom around the current view centre (for toolbar + / - buttons)."""
        if not len(self.points):
            return
        span = float(getattr(self, "fit_span", 0.0) or 0.0) or float(self.span.max())
        self.dist = min(max(self.dist * factor, span * 0.05), span * 30.0)
        self.render()
        if self.on_change:
            self.on_change()

    def set_point_size(self, size: int) -> None:
        self.point_size = max(1, min(3, int(size)))
        self.render()

    def info(self) -> dict:
        return {"points_total": int(self.total), "points_shown": int(len(self.points)),
                "span": [round(float(v), 3) for v in self.span], "stats_scope": "displayed_points",
                "center": [round(float(v), 3) for v in self.center],
                "outlier_ratio": round(self.outlier_ratio, 4)}

    def describe(self) -> str:
        s = self.span
        text = (f"顯示 {len(self.points):,}／共 {self.total:,} 點 · 預覽範圍 {s[0]:.1f}×{s[1]:.1f}×{s[2]:.1f}（地圖比例單位）")
        if self.outlier_ratio > 0.01:
            text += " · 已自動對焦至主體，縮小可看遠處雜點"
        return text

    def _rotation(self):
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        return np.array([[cy, 0.0, sy], [sy * sp, cp, -cy * sp], [-sy * cp, sp, cy * cp]])

    def _screen_origin(self, width: int, height: int) -> tuple[float, float]:
        return width / 2.0 + self.pan_x, height / 2.0 + self.pan_y

    def _project(self, width: int, height: int):
        rot = self._rotation()
        cam = (self.points - self.center) @ rot.T
        depth = cam[:, 2] + self.dist
        focal = height * 1.3
        ok = depth > 1e-6
        sx = np.full(len(self.points), -1)
        sy = np.full(len(self.points), -1)
        x, y = self._screen_origin(width, height)
        sx[ok] = (x + focal * cam[ok, 0] / depth[ok]).astype(int)
        sy[ok] = (y - focal * cam[ok, 1] / depth[ok]).astype(int)
        return sx, sy, depth, ok, rot, focal

    def render(self) -> None:
        width = max(self.box.get_allocated_width(), 320)
        height = max(self.height, 200)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:, :] = self.BG
        if len(self.points):
            sx, sy, depth, ok, _, _ = self._project(width, height)
            inside = ok & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
            if np.any(inside):
                d = depth[inside]
                shade = (0.50 + 0.50 * (1.0 - (d - d.min()) / max(d.max() - d.min(), 1e-9)))[:, None]
                order = np.argsort(d)[::-1]
                px = sx[inside][order]
                py = sy[inside][order]
                shaded = (self.colors[inside][order] * shade[order]).astype(np.uint8)
                flat_canvas = canvas.reshape(-1, 3)
                ps = int(getattr(self, "point_size", 2))
                if ps <= 1:
                    flat_canvas[py * width + px] = shaded
                elif ps == 2:
                    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                        nx, ny = px + ox, py + oy
                        m = (nx < width) & (ny < height)
                        flat_canvas[ny[m] * width + nx[m]] = shaded[m]
                else:
                    for ox in (-1, 0, 1):
                        for oy in (-1, 0, 1):
                            nx, ny = px + ox, py + oy
                            m = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
                            flat_canvas[ny[m] * width + nx[m]] = shaded[m]
            x, y = map(int, self._screen_origin(width, height))
            for o in range(-5, 6):
                for xx, yy in ((x + o, y), (x, y + o)):
                    if 0 <= xx < width and 0 <= yy < height:
                        canvas[yy, xx] = self.MARK
        data = GLib.Bytes(canvas.tobytes())
        self.image.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_bytes(data, GdkPixbuf.Colorspace.RGB, False, 8, width, height, width * 3))

    def reset_view(self) -> None:
        self.center = self.initial_center.copy()
        self.yaw, self.pitch = 0.7, 0.45
        self.pan_x, self.pan_y = 0.0, 0.0
        self.dist = float(self.fit_span * 1.7)
        self.render()
        if self.on_change:
            self.on_change()

    def on_press(self, _w, event) -> bool:
        if event.button == 1 and event.type == Gdk.EventType._2BUTTON_PRESS:
            self.recenter(event.x, event.y)
            return True
        return False

    def on_drag_begin(self, gesture, _x: float, _y: float) -> None:
        self._drag_last[id(gesture)] = (0.0, 0.0)

    def on_drag_end(self, gesture, _x: float, _y: float) -> None:
        self._drag_last.pop(id(gesture), None)

    def on_drag_update(self, gesture, offset_x: float, offset_y: float, pan: bool) -> None:
        if not len(self.points):
            return
        last = self._drag_last.get(id(gesture), (0.0, 0.0))
        dx, dy = offset_x - last[0], offset_y - last[1]
        self._drag_last[id(gesture)] = (offset_x, offset_y)
        do_pan = pan or bool(getattr(self, "pan_mode", False))
        if not do_pan:
            self.yaw += dx * 0.008
            self.pitch = (self.pitch + dy * 0.008 + np.pi) % (2.0 * np.pi) - np.pi
        else:
            self.pan_x += dx
            self.pan_y += dy
        self.render()
        if self.on_change:
            self.on_change()

    def on_scroll(self, _w, event) -> bool:
        if not len(self.points):
            return False
        old = self.dist
        if event.direction == Gdk.ScrollDirection.UP:
            self.dist /= 1.15
        elif event.direction == Gdk.ScrollDirection.DOWN:
            self.dist *= 1.15
        elif event.direction == Gdk.ScrollDirection.SMOOTH:
            self.dist *= 1.15 ** float(getattr(event, "delta_y", 0.0))
        else:
            return False
        span = float(getattr(self, "fit_span", 0.0) or 0.0) or float(self.span.max())
        self.dist = min(max(self.dist, span * 0.05), span * 30.0)
        if self.dist != old and old > 0:
            width = max(self.box.get_allocated_width(), 320)
            height = max(self.height, 200)
            focal = height * 1.3
            rot = self._rotation()
            shift = (old - self.dist) / focal
            right, up = rot.T[:, 0], -rot.T[:, 1]
            x, y = self._screen_origin(width, height)
            self.center = (self.center + right * (event.x - x) * shift
                           + up * (event.y - y) * shift)
        self.render()
        return True

    def recenter(self, x: float, y: float) -> None:
        if not len(self.points):
            return
        width = max(self.box.get_allocated_width(), 320)
        sx, sy, _, ok, _, _ = self._project(width, max(self.height, 200))
        cand = ok & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < max(self.height, 200))
        if not np.any(cand):
            return
        d2 = (sx[cand] - x) ** 2 + (sy[cand] - y) ** 2
        if float(d2.min()) > 18.0 ** 2:
            return
        idx = np.flatnonzero(cand)[int(d2.argmin())]
        self.center = self.points[idx].copy()
        self.pan_x, self.pan_y = 0.0, 0.0
        self.render()
        if self.on_change:
            self.on_change()


def _viewer_toolbar(viewer: MapViewer) -> Gtk.Box:
    """Beginner-friendly camera presets, zoom, trackpad pan toggle, and point size."""
    bar = Gtk.Box(spacing=4)
    for label, preset, tip in (
        ("俯視", "top", "從正上方往下看整片地形"),
        ("側視", "side", "從側面看高度起伏"),
        ("重設視角", "iso", "回到預設 3D 視角"),
    ):
        btn = Gtk.Button(label=label)
        btn.get_style_context().add_class("pill-btn")
        btn.set_tooltip_text(tip)
        btn.connect("clicked", lambda _b, p=preset: viewer.set_preset(p))
        bar.pack_start(btn, False, False, 0)
    zoom_in = Gtk.Button(label="放大 ＋")
    zoom_in.get_style_context().add_class("pill-btn")
    zoom_in.connect("clicked", lambda _b: viewer.zoom_by(1.0 / 1.25))
    zoom_out = Gtk.Button(label="縮小 －")
    zoom_out.get_style_context().add_class("pill-btn")
    zoom_out.connect("clicked", lambda _b: viewer.zoom_by(1.25))
    bar.pack_start(zoom_in, False, False, 0)
    bar.pack_start(zoom_out, False, False, 0)
    pan_toggle = Gtk.ToggleButton(label="移動模式")
    pan_toggle.get_style_context().add_class("pill-btn")
    pan_toggle.set_tooltip_text("開啟後，用左鍵拖曳即可移動點雲（筆電觸控板很好用）")
    pan_toggle.connect("toggled", lambda btn: setattr(viewer, "pan_mode", btn.get_active()))
    bar.pack_start(pan_toggle, False, False, 0)
    size_toggle = Gtk.ToggleButton(label="加粗點雲")
    size_toggle.get_style_context().add_class("pill-btn")
    size_toggle.set_active(True)
    size_toggle.set_tooltip_text("切換點雲顯示粗細，讓畫面更容易看清楚")
    size_toggle.connect("toggled", lambda btn: viewer.set_point_size(2 if btn.get_active() else 1))
    bar.pack_start(size_toggle, False, False, 0)
    return bar


class MapViewerWindow(Gtk.Window):
    """A big standalone 3D inspection window (the in-panel viewer stays as a preview)."""

    def __init__(self) -> None:
        super().__init__(title="3D 點雲檢視")
        self.set_default_size(1100, 780)
        self.viewer = MapViewer(expand=True)
        self.viewer.on_change = self.update_label
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, margin=10)
        self.add(box)
        top = Gtk.Box(spacing=6)
        top.pack_start(_viewer_toolbar(self.viewer), True, True, 0)
        self.fullscreen_button = Gtk.Button(label="全螢幕（F11）")
        self.fullscreen_button.get_style_context().add_class("pill-btn")
        self.fullscreen_button.connect("clicked", self.toggle_fullscreen)
        top.pack_end(self.fullscreen_button, False, False, 0)
        box.pack_start(top, False, False, 0)
        box.pack_start(self.viewer.box, True, True, 0)
        row = Gtk.Box(spacing=6)
        self.label = css_label("", "hint", wrap=True)
        self.label.set_selectable(True)
        row.pack_start(self.label, True, True, 0)
        row.pack_end(css_label("左鍵旋轉 · 雙擊對焦 · 右鍵（或移動模式）平移 · 滾輪縮放", "hint"), False, False, 0)
        box.pack_start(row, False, False, 0)
        self.connect("window-state-event", self.on_window_state)
        self.connect("key-press-event", self.on_key_press)

    def toggle_fullscreen(self, _button=None) -> None:
        if self.get_window().get_state() & Gdk.WindowState.FULLSCREEN:
            self.unfullscreen()
        else:
            self.fullscreen()

    def on_window_state(self, _window, event) -> bool:
        fullscreen = event.new_window_state & Gdk.WindowState.FULLSCREEN
        self.fullscreen_button.set_label("離開全螢幕（Esc）" if fullscreen else "全螢幕（F11）")
        return False

    def on_key_press(self, _window, event) -> bool:
        if event.keyval == Gdk.KEY_F11:
            self.toggle_fullscreen()
            return True
        if event.keyval == Gdk.KEY_Escape and self.get_window().get_state() & Gdk.WindowState.FULLSCREEN:
            self.unfullscreen()
            return True
        return False

    def update_label(self) -> None:
        self.label.set_text(self.viewer.describe())

    def open_cloud(self, label: str, cloud: jobs.CloudPreview) -> None:
        self.viewer.set_cloud(cloud)
        self.set_title(f"3D 點雲檢視 — {label}")
        self.update_label()
        self.show_all()
        self.present()


class App(Gtk.Window):
    def __init__(self) -> None:
        super().__init__(title=TITLE)
        display = Gdk.Display.get_default()
        monitor = (display.get_primary_monitor() or (display.get_monitor(0) if display.get_n_monitors() > 0 else None)) if display else None
        if monitor is not None:
            area = monitor.get_workarea()
            self.set_default_size(min(1260, max(900, area.width - 36)), min(760, max(580, area.height - 80)))
        else:
            self.set_default_size(1240, 740)
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        screen = Gdk.Screen.get_default()
        if screen is not None:
            Gtk.StyleContext.add_provider_for_screen(screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        self.prefs = jobs.load_ui_prefs()
        self.engines = jobs.engine_status()
        pref_engine = self.prefs.get("engine")
        if pref_engine in self.engines and self.engines[pref_engine]["ready"]:
            self.engine = pref_engine
        else:
            # Only the original engine exports the ZIP the localization side imports.
            self.engine = "original" if self.engines["original"]["ready"] or not self.engines["moge3"]["ready"] else "moge3"

        self.radios: dict[str, Gtk.RadioButton] = {}
        self.selected: str | None = None
        self.log_offset: int | None = None
        self.log_complete = False
        self.shown: tuple[str, str] | None = None
        self.signature: tuple | None = None
        self.job_listing: dict[str, dict] = {}
        self.plot_points: list = []
        self.plot_width = 0
        self.cruise_maps: dict[str, tuple[bool, str]] = {}
        self.autoscroll = True
        self.readiness_source = 0
        self.submitting = False
        self.closing = False
        self.job_cache: dict = {}
        self.name_auto = True
        self.last_browse_dir: str = self.prefs.get("last_browse_dir") or ""
        self.cloud_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cloud-preview")
        self.inspect_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-inspect")
        self.cloud_future = None
        self.cloud_preview = None
        self.inspect_future = None
        self.inspect_key: tuple[str, ...] = ()
        self.video_inspection: dict | None = None
        self._fix_name_suggestion: str | None = None
        self._unapproved_map_job_id: str | None = None

        self._build()
        jobs.mark_interrupted()
        self.connect("delete-event", self.on_close)
        self.connect("focus-in-event", self.schedule_readiness)
        self.on_engine_changed()
        self._apply_suggested_name()
        self.tick()
        GLib.timeout_add(1000, self.tick)

    # ------------------------------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = Gtk.HeaderBar(title=TITLE, show_close_button=True)
        header.set_custom_title(Gtk.Box())
        header.get_style_context().add_class("workbench-header")
        brand = Gtk.Box(spacing=9)
        brand.pack_start(Gtk.Image.new_from_icon_name("mark-location-symbolic", Gtk.IconSize.LARGE_TOOLBAR), False, False, 0)
        brand.pack_start(css_label("無人機地圖工作台", "section-title"), False, False, 0)
        header.pack_start(brand)

        diagnostics = Gtk.Button(label="系統檢查")
        diagnostics.set_tooltip_text("檢查顯示卡、記憶體、硬碟空間與建圖工具是否就緒")
        diagnostics.connect("clicked", self.open_diagnostics)
        header.pack_end(diagnostics)

        guide_btn = Gtk.Button(label="新手指南")
        guide_btn.set_tooltip_text("開啟白話操作步驟、拍攝小建議與常見問題排除")
        guide_btn.connect("clicked", self.open_guide)
        header.pack_end(guide_btn)

        self.switch_pane = Gtk.Button(label="查看任務")
        self.switch_pane.set_no_show_all(True)
        self.switch_pane.connect("clicked", lambda _b: self.set_compact_page(not self.show_tasks))
        header.pack_end(self.switch_pane)
        self.set_titlebar(header)

        root = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True, margin=10)
        self.get_style_context().add_class("workbench")
        self.add(root)

        inputs = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin_end=8)
        inputs.set_size_request(368, -1)
        inputs.pack_start(workspace_heading("list-add-symbolic", "建立任務"), False, False, 0)
        inputs.pack_start(self._engine_bar(), False, False, 0)

        self.workflow = Gtk.Notebook()
        self.workflow.get_style_context().add_class("workflow")
        for (form, actions), title in ((self._map_page(), "① 建圖（影片→地圖）"), (self._cruise_page(), "② 巡航定位")):
            page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            page_scroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
            page_scroll.set_min_content_height(180)
            page_scroll.set_propagate_natural_height(False)
            page_scroll.add(form)
            page.pack_start(page_scroll, True, True, 0)
            sep = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
            page.pack_start(sep, False, False, 0)
            actions.set_property("margin", 8)
            page.pack_end(actions, False, False, 0)
            self.workflow.append_page(page, Gtk.Label(label=title))
        inputs.pack_start(self.workflow, True, True, 0)

        self.inputs, self.tasks = inputs, self._right()
        root.pack1(inputs, False, True)
        root.pack2(self.tasks, True, True)
        root.set_position(418)
        self.compact = False
        self.show_tasks = False
        root.connect("size-allocate", self.on_workspace_size)

        for widget, signal in (
            (self.name, "changed"),
            (self.out, "changed"),
            (self.camera_confirm, "toggled"),
            (self.dense_check, "toggled"),
            (self.map_dir, "changed"),
            (self.query, "changed"),
        ):
            widget.connect(signal, self.schedule_readiness)

    def on_workspace_size(self, _root, allocation) -> None:
        compact = allocation.width < 880
        if compact != self.compact:
            self.compact = compact
            GLib.idle_add(self.set_compact_page, self.show_tasks)

    def set_compact_page(self, tasks: bool) -> None:
        self.show_tasks = tasks
        self.switch_pane.set_label("建立任務" if tasks else "查看任務")
        self.switch_pane.set_visible(self.compact)
        self.inputs.set_visible(not self.compact or not tasks)
        self.tasks.set_visible(not self.compact or tasks)

    def _engine_bar(self) -> Gtk.Widget:
        frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
        frame.get_style_context().add_class("panel")
        frame.get_style_context().add_class("panel-padding")
        ready = [key for key in ("original", "moge3") if self.engines[key]["ready"]]
        if not ready:
            row = Gtk.Box(spacing=8)
            row.pack_start(css_label("建圖工具尚未安裝完成", "warn"), True, True, 0)
            btn = Gtk.Button(label="檢查環境")
            btn.get_style_context().add_class("pill-btn")
            btn.connect("clicked", self.open_diagnostics)
            row.pack_end(btn, False, False, 0)
            frame.pack_start(row, False, False, 0)
            frame.pack_start(css_label("請關閉視窗，在終端機的 mapping 資料夾執行 bash 安裝.sh（可重複執行）。", "hint", wrap=True), False, False, 0)
        elif len(ready) == 1:
            name = "MoGe-3 標準版" if ready[0] == "moge3" else "原始版（支援場域匯出）"
            frame.pack_start(css_label(f"✓ 建圖引擎已就緒 · {name}", "ready", wrap=True), False, False, 0)
        else:
            choices = Gtk.Box(spacing=10)
            choices.pack_start(css_label("建圖模式", "step"), False, False, 0)
            group = None
            for key in ready:
                label = "MoGe-3" if key == "moge3" else "原始版（建議，可匯出場域 ZIP）"
                radio = Gtk.RadioButton.new_with_label_from_widget(group, label)
                radio.set_tooltip_text(self.engines[key]["label"])
                if group is None:
                    group = radio
                radio.set_active(key == self.engine)
                radio.connect("toggled", self.on_engine_toggled, key)
                self.radios[key] = radio
                choices.pack_start(radio, False, False, 0)
            frame.pack_start(choices, False, False, 0)
            self.engine_hint = css_label("", "hint", wrap=True)
            frame.pack_start(self.engine_hint, False, False, 0)
        return frame

    def _step_frame(self, header_widget: Gtk.Widget, *children: Gtk.Widget) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.get_style_context().add_class("panel")
        box.get_style_context().add_class("panel-padding")
        box.pack_start(header_widget, False, False, 0)
        for child in children:
            box.pack_start(child, False, False, 0)
        return box

    def _map_page(self) -> tuple[Gtk.Widget, Gtk.Widget]:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=8)

        # --- step 1: videos ---
        step1_row, self.map_badge1, self.map_step1 = make_step_header("1", "加入建圖影片")
        video_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        # Col 0: full path, Col 1: friendly display name
        self.video_store = Gtk.ListStore(str, str)
        self.video_view = Gtk.TreeView(model=self.video_store, headers_visible=False)
        self.video_view.set_tooltip_column(0)
        self.video_view.append_column(
            Gtk.TreeViewColumn("影片", Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.END), text=1)
        )
        self.video_view.get_selection().set_mode(Gtk.SelectionMode.MULTIPLE)
        self.video_view.drag_dest_set(
            Gtk.DestDefaults.ALL, [Gtk.TargetEntry.new("text/uri-list", 0, 0)], Gdk.DragAction.COPY
        )
        self.video_view.connect("drag-data-received", self.on_video_drop)
        scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.NONE, hscrollbar_policy=Gtk.PolicyType.NEVER)
        scroll.set_size_request(-1, 64)
        scroll.add(self.video_view)
        drop_zone = Gtk.Overlay()
        drop_zone.add(scroll)
        self.drop_hint = css_label("把影片檔或整個資料夾拖進來，或點下方按鈕加入", "hint", wrap=True)
        self.drop_hint.set_halign(Gtk.Align.CENTER)
        self.drop_hint.set_valign(Gtk.Align.CENTER)
        self.drop_hint.set_justify(Gtk.Justification.CENTER)
        drop_zone.add_overlay(self.drop_hint)
        drop_zone.set_overlay_pass_through(self.drop_hint, True)
        drop_wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        drop_wrap.get_style_context().add_class("drop-wrap")
        drop_wrap.pack_start(drop_zone, True, True, 0)
        video_list.pack_start(drop_wrap, False, False, 0)

        row1 = Gtk.Box(spacing=6)
        self.add_files_button = Gtk.Button(label="加入影片檔…")
        self.add_files_button.set_tooltip_text("挑選一部或多部影片（按住 Ctrl 可一次多選）")
        self.add_files_button.connect("clicked", self.add_files)
        self.add_folder_button = Gtk.Button(label="加入整個資料夾…")
        self.add_folder_button.set_tooltip_text("選一個資料夾，系統會自動找出裡面所有影片")
        self.add_folder_button.connect("clicked", self.add_folder)
        row1.pack_start(self.add_files_button, True, True, 0)
        row1.pack_start(self.add_folder_button, True, True, 0)
        video_list.pack_start(row1, False, False, 0)

        row2 = Gtk.Box(spacing=6)
        remove_button = Gtk.Button(label="移除選取")
        remove_button.get_style_context().add_class("pill-btn")
        remove_button.set_tooltip_text("只從清單移除，不會刪掉電腦上的影片檔")
        remove_button.connect("clicked", self.remove_videos)
        clear_button = Gtk.Button(label="清空清單")
        clear_button.get_style_context().add_class("pill-btn")
        clear_button.set_tooltip_text("清空全部項目（不會刪掉原始檔案）")
        clear_button.connect("clicked", lambda _b: self.video_store.clear())
        row2.pack_start(remove_button, False, False, 0)
        row2.pack_start(clear_button, False, False, 0)
        selection = self.video_view.get_selection()
        remove_button.set_sensitive(False)
        selection.connect("changed", lambda sel: remove_button.set_sensitive(sel.count_selected_rows() > 0))
        row2.show_all()
        row2.set_no_show_all(True)
        row2.hide()

        def update_video_actions(model, *_args):
            filled = bool(len(model))
            row2.set_visible(filled)
            self.drop_hint.set_no_show_all(filled)
            self.drop_hint.set_visible(not filled)

        for sig in ("row-inserted", "row-deleted"):
            self.video_store.connect(sig, update_video_actions)
            self.video_store.connect(sig, self.on_video_batch_changed)
        video_list.pack_start(row2, False, False, 0)

        self.video_meta_label = css_label("", "hint", wrap=True)
        self.video_meta_label.set_no_show_all(True)
        self.video_warn_label = css_label("", "warn", wrap=True)
        self.video_warn_label.set_no_show_all(True)
        self.video_feedback = css_label("", "hint", wrap=True)
        self.video_feedback.set_no_show_all(True)
        for lbl in (self.video_meta_label, self.video_warn_label, self.video_feedback):
            video_list.pack_start(lbl, False, False, 0)
        page.pack_start(self._step_frame(step1_row, video_list), False, False, 0)

        # --- step 2: camera ---
        page.pack_start(self._camera_section(), False, False, 0)

        # --- step 3: name & advanced options ---
        step3_row, self.map_badge3, self.map_step3 = make_step_header("3", "任務命名與選項")
        name_row = Gtk.Box(spacing=6)
        self.name = Gtk.Entry(text="site", hexpand=True, width_chars=12, placeholder_text="例如 wulai_01")
        self.name.set_tooltip_text("幫這張地圖取個好辨識的名字（建議用英文與數字）")
        self.name.connect("changed", self.on_name_edited)
        auto_name_btn = Gtk.Button(label="自動命名")
        auto_name_btn.get_style_context().add_class("pill-btn")
        auto_name_btn.set_tooltip_text("依影片名稱或日期自動產生不會重複的新名稱")
        auto_name_btn.connect("clicked", lambda _b: self._apply_suggested_name(force=True))
        name_row.pack_start(self.name, True, True, 0)
        name_row.pack_start(auto_name_btn, False, False, 0)

        self.name_note = css_label("", "hint", wrap=True)
        self.name_note.set_no_show_all(True)

        default_out = self.prefs.get("out_dir") or str(jobs.REPO / "acam_out")
        self.out = Gtk.Entry(text=default_out, hexpand=True, width_chars=12)
        self.out.set_tooltip_text("建好的地圖與模型會存在這個資料夾")
        self.out.connect("changed", self.on_out_changed)
        self.dense_check = Gtk.CheckButton(label="產生精細稠密點雲（畫質較細但計算較久）")
        self.dense_check.get_child().set_line_wrap(True)
        self.dense_check.set_active(self._dense_default())
        self.storage_summary = css_label("", "hint", wrap=True)

        adv = Gtk.Expander(label="進階設定（儲存位置、精細模型）")
        adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, margin_top=6)
        out_row = Gtk.Box(spacing=6)
        out_row.pack_start(Gtk.Label(label="儲存位置", xalign=0), False, False, 0)
        out_row.pack_start(self.out, True, True, 0)
        out_row.pack_start(self.chooser_button(self.out, "folder"), False, False, 0)
        adv_box.pack_start(out_row, False, False, 0)
        adv_box.pack_start(self.dense_check, False, False, 0)
        adv.add(adv_box)

        page.pack_start(self._step_frame(step3_row, name_row, self.name_note, self.storage_summary, adv), False, False, 0)

        # --- pinned bottom actions ---
        go = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        readiness_box = Gtk.Box(spacing=6)
        readiness_box.get_style_context().add_class("readiness")
        self.map_readiness_box = readiness_box
        self.map_readiness = css_label("", "notready", wrap=True)
        readiness_box.pack_start(self.map_readiness, True, True, 0)
        self.fix_name_button = Gtk.Button(label="自動改名")
        self.fix_name_button.get_style_context().add_class("pill-btn")
        self.fix_name_button.set_no_show_all(True)
        self.fix_name_button.connect("clicked", self.on_fix_duplicate_name)
        readiness_box.pack_end(self.fix_name_button, False, False, 0)
        go.pack_start(readiness_box, False, False, 0)

        self.start_map_button = Gtk.Button(label="開始建圖")
        for style in ("go", "suggested-action"):
            self.start_map_button.get_style_context().add_class(style)
        self.start_map_button.connect("clicked", self.start_map)
        go.pack_start(self.start_map_button, False, False, 0)
        return page, go

    def _camera_section(self) -> Gtk.Widget:
        step2_row, self.map_badge2, self.map_step2 = make_step_header("2", "選擇拍攝相機")
        help_btn = Gtk.Button(label="？")
        help_btn.get_style_context().add_class("pill-btn")
        help_btn.set_tooltip_text("不知道怎麼選相機設定？點這裡看白話說明")
        help_btn.connect("clicked", self.show_camera_help)
        step2_row.pack_end(help_btn, False, False, 0)

        self.calibration_pick = Gtk.ComboBoxText()
        self.calibration_pick.get_cells()[0].set_property("ellipsize", Pango.EllipsizeMode.END)
        self.calibration_pick.connect("changed", self.on_camera_batch_changed)
        row = Gtk.Box(spacing=6)
        add_profile = Gtk.Button(label="匯入相機檔…")
        add_profile.set_tooltip_text("匯入工程人員提供的相機設定檔（.json）")
        add_profile.connect("clicked", self.import_camera)
        row.pack_start(add_profile, True, True, 0)
        self.calibrate_button = Gtk.Button(label="校正新相機…")
        self.calibrate_button.set_tooltip_text("用一段棋盤格影片量出這台相機的設定（拍法請按「？」）")
        self.calibrate_button.connect("clicked", self.calibrate_camera)
        row.pack_start(self.calibrate_button, True, True, 0)

        self.camera_note = css_label("", "hint", wrap=True)
        self.camera_confirm = Gtk.CheckButton(label="確認這批影片為同一台相機、相同錄影模式拍攝")
        self.camera_confirm.get_child().set_line_wrap(True)
        return self._step_frame(step2_row, self.calibration_pick, row, self.camera_note, self.camera_confirm)

    def show_camera_help(self, button: Gtk.Button) -> None:
        popover = Gtk.Popover.new(button)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, margin=12)
        box.pack_start(css_label("不知道怎麼選相機設定？", "step"), False, False, 0)
        box.pack_start(css_label(
            "1. 若使用既有的 Parrot ANAFI 無人機（1280×720）拍攝：\n"
            "    直接選「內建預設 · Parrot ANAFI」即可。\n"
            "2. 已有這台相機的 .json 檔：\n"
            "    按「匯入相機檔…」匯入一次，以後都可直接選。\n"
            "3. 其他相機（每台相機、每種錄影模式只需做一次）：\n"
            "    ① 按下面的「開啟棋盤格圖」，在平面螢幕上放到全螢幕，或印出來貼在硬板上。\n"
            "    ② 用和建圖相同的解析度與變焦、關閉防手震，拍 30～60 秒：\n"
            "       整張棋盤格都要在畫面內，慢慢移到四個角落和邊緣，並從不同角度傾斜。\n"
            "    ③ 影片檔名改成相機名稱，按「校正新相機…」選它。建圖時會自動修正鏡頭變形。\n\n"
            "注意：不同機型或不同畫面比例的影片請分開建圖。\n"
            "拍建圖影片時畫面左右要保持水平（用雲台或穩定器），並飛過不同方向，否則地圖不能匯出給定位電腦。",
            "hint", wrap=True,
        ), False, False, 0)
        board = Gtk.Button(label="開啟棋盤格圖")
        board.connect("clicked", lambda _button: self.open_path(jobs.REPO / "docs/chessboard_9x6.svg"))
        box.pack_start(board, False, False, 0)
        popover.add(box)
        popover.show_all()

    def _cruise_page(self) -> tuple[Gtk.Widget, Gtk.Widget]:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=8)

        # --- step 1: map ---
        step1_row, self.cruise_badge1, self.cruise_step1 = make_step_header("1", "選擇已確認的地圖")
        map_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.map_pick = Gtk.ComboBoxText()
        self.map_pick.get_cells()[0].set_property("ellipsize", Pango.EllipsizeMode.END)
        self.map_pick.set_tooltip_text("✓ 表示已完成 3D 檢查可用；○ 表示還需先檢查確認")
        self.map_pick.append("", "尚無此模式的建圖紀錄")
        self.map_pick.set_active_id("")
        self.map_pick.set_sensitive(False)
        self.map_pick.connect("changed", self.on_map_pick)
        map_box.pack_start(self.map_pick, False, False, 0)

        row = Gtk.Box(spacing=6)
        self.map_dir = Gtk.Entry(hexpand=True, placeholder_text="或拖曳／選擇地圖資料夾", width_chars=12)
        self.map_dir.drag_dest_set(
            Gtk.DestDefaults.ALL, [Gtk.TargetEntry.new("text/uri-list", 0, 0)], Gdk.DragAction.COPY
        )
        self.map_dir.connect("drag-data-received", self.on_single_drop, "folder")
        self.map_dir.connect("changed", self.on_map_path_changed)
        row.pack_start(self.map_dir, True, True, 0)
        row.pack_start(self.chooser_button(self.map_dir, "folder"), False, False, 0)
        map_box.pack_start(row, False, False, 0)

        self.map_pick_hint = css_label("", "hint", wrap=True)
        map_box.pack_start(self.map_pick_hint, False, False, 0)
        self.goto_inspect_button = Gtk.Button(label="前往 3D 檢查並確認這張地圖")
        self.goto_inspect_button.get_style_context().add_class("pill-btn")
        self.goto_inspect_button.set_no_show_all(True)
        self.goto_inspect_button.connect("clicked", self.goto_unapproved_map)
        map_box.pack_start(self.goto_inspect_button, False, False, 0)
        page.pack_start(self._step_frame(step1_row, map_box), False, False, 0)

        # --- step 2: query video ---
        step2_row, self.cruise_badge2, self.cruise_step2 = make_step_header("2", "選擇巡航影片")
        query_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        row = Gtk.Box(spacing=6)
        self.query = Gtk.Entry(hexpand=True, placeholder_text="拖曳影片到這裡，或按右側選擇", width_chars=12)
        self.query.set_tooltip_text("挑選想要計算飛行航跡的新影片")
        self.query.drag_dest_set(
            Gtk.DestDefaults.ALL, [Gtk.TargetEntry.new("text/uri-list", 0, 0)], Gdk.DragAction.COPY
        )
        self.query.connect("drag-data-received", self.on_single_drop, "video")
        row.pack_start(self.query, True, True, 0)
        row.pack_start(self.chooser_button(self.query, "video"), False, False, 0)
        query_box.pack_start(row, False, False, 0)
        query_box.pack_start(css_label("請使用與建圖相同的無人機相機拍攝之影片。", "hint", wrap=True), False, False, 0)
        page.pack_start(self._step_frame(step2_row, query_box), False, False, 0)

        # --- step 3: optional route name ---
        step3_row, _, _ = make_step_header("3", "航線名稱（選填）")
        self.route = Gtk.Entry(placeholder_text="留空將自動使用影片檔名", width_chars=12)
        page.pack_start(self._step_frame(step3_row, self.route), False, False, 0)

        # --- pinned bottom actions ---
        go = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        cruise_ready_box = Gtk.Box(spacing=6)
        cruise_ready_box.get_style_context().add_class("readiness")
        self.cruise_readiness_box = cruise_ready_box
        self.cruise_readiness = css_label("", "notready", wrap=True)
        cruise_ready_box.pack_start(self.cruise_readiness, True, True, 0)
        go.pack_start(cruise_ready_box, False, False, 0)

        self.start_cruise_button = Gtk.Button(label="開始巡航定位")
        for style in ("go", "suggested-action"):
            self.start_cruise_button.get_style_context().add_class(style)
        self.start_cruise_button.connect("clicked", self.start_cruise)
        go.pack_start(self.start_cruise_button, False, False, 0)
        return page, go

    def _right(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin_start=8)
        heading = workspace_heading("view-list-symbolic", "任務中心")
        self.task_summary = css_label("尚無任務", "hint")
        heading.pack_end(self.task_summary, False, False, 0)
        box.pack_start(heading, False, False, 0)

        filters = Gtk.Box(spacing=8)
        self.task_filters = filters
        self.job_search = Gtk.SearchEntry(placeholder_text="搜尋任務名稱或類型…", hexpand=True)
        self.job_search.get_accessible().set_name("搜尋任務")
        self.job_search.connect("changed", self.on_job_filter)
        filters.pack_start(self.job_search, True, True, 0)
        self.job_filter = Gtk.ComboBoxText()
        for key, label in TASK_FILTERS:
            self.job_filter.append(key, label)
        self.job_filter.set_active_id("all")
        self.job_filter.get_accessible().set_name("依狀態篩選任務")
        self.job_filter.connect("changed", self.on_job_filter)
        filters.pack_start(self.job_filter, False, False, 0)
        filters.show_all()
        box.pack_start(filters, False, False, 0)

        # Cols: id, name, kind, status_label, created, status_color
        self.job_store = Gtk.ListStore(str, str, str, str, str, str)
        self.job_view = Gtk.TreeView(model=self.job_store, enable_search=False)
        self.job_view.get_style_context().add_class("task-list")
        for index, (title, width) in enumerate((("任務名稱", 120), ("類型", 76), ("狀態", 104), ("建立時間", 102)), start=1):
            renderer = Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.END)
            if index == 3:
                renderer.set_property("weight", Pango.Weight.BOLD)
                column = Gtk.TreeViewColumn(title, renderer, text=index, foreground=5)
            else:
                column = Gtk.TreeViewColumn(title, renderer, text=index)
            column.set_min_width(width)
            column.set_expand(index == 1)
            self.job_view.append_column(column)
        self.job_view.get_selection().connect("changed", self.on_select)
        scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.IN)
        scroll.set_size_request(-1, 102)
        scroll.add(self.job_view)

        # Welcoming empty state with 4-step workflow overview
        empty = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, valign=Gtk.Align.CENTER, margin=16)
        empty.set_halign(Gtk.Align.CENTER)
        self.empty_terrain = Gtk.Image.new_from_file(str(jobs.REPO / "gui/terrain-preview.png"))
        self.empty_terrain.get_accessible().set_name("地形示意圖")
        self.empty_title = css_label("", "empty-title")
        self.empty_title.set_xalign(0.5)
        self.empty_hint = css_label("", "hint", wrap=True)
        self.empty_hint.set_xalign(0.5)
        self.empty_hint.set_justify(Gtk.Justification.CENTER)
        empty.pack_start(self.empty_terrain, False, False, 0)
        empty.pack_start(self.empty_title, False, False, 0)
        empty.pack_start(self.empty_hint, False, False, 0)

        flow = Gtk.Box(spacing=8, halign=Gtk.Align.CENTER, margin_top=4)
        self.empty_flow = flow
        for num, heading_txt, sub_txt in (
            ("1", "加入影片建圖", "拖入影片並選相機"),
            ("2", "3D 檢查確認", "旋轉點雲確認完整"),
            ("3", "新影片巡航", "自動計算飛行航跡"),
            ("4", "查看或交付", "開結果或匯出 ZIP"),
        ):
            card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
            card.get_style_context().add_class("flow-card")
            top_row = Gtk.Box(spacing=6)
            top_row.pack_start(css_label(num, "flow-step-num"), False, False, 0)
            top_row.pack_start(css_label(heading_txt, "step"), False, False, 0)
            card.pack_start(top_row, False, False, 0)
            card.pack_start(css_label(sub_txt, "hint"), False, False, 0)
            flow.pack_start(card, False, False, 0)
        empty.pack_start(flow, False, False, 0)

        btn_row = Gtk.Box(spacing=10, halign=Gtk.Align.CENTER, margin_top=6)
        self.empty_action = Gtk.Button()
        self.empty_action.get_style_context().add_class("go")
        self.empty_action.connect("clicked", self.on_empty_action)
        self.empty_guide_button = Gtk.Button(label="查看新手指南")
        self.empty_guide_button.connect("clicked", self.open_guide)
        btn_row.pack_start(self.empty_action, False, False, 0)
        btn_row.pack_start(self.empty_guide_button, False, False, 0)
        empty.pack_start(btn_row, False, False, 0)

        empty_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, height_request=140)
        empty_panel.get_style_context().add_class("empty-panel")
        empty_panel.pack_start(empty, True, True, 0)
        self.job_list_panel = Gtk.Stack()
        self.job_list_panel.set_vhomogeneous(False)
        self.job_list_panel.add_named(scroll, "list")
        self.job_list_panel.add_named(empty_panel, "empty")
        self.job_list_panel.show_all()
        box.pack_start(self.job_list_panel, False, True, 0)

        # Selected task header card (compact 2-row header + progress when running)
        info = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        info.get_style_context().add_class("panel")
        info.get_style_context().add_class("panel-padding")
        top_row = Gtk.Box(spacing=10)
        self.title_label = css_label("尚未選擇任務", "task-title")
        self.title_label.set_ellipsize(Pango.EllipsizeMode.END)
        self.status_label = css_label("在左側建立任務，或從上方選擇紀錄。", "hint", wrap=True)
        top_row.pack_start(self.title_label, False, False, 0)
        top_row.pack_start(self.status_label, True, True, 0)
        self.stage_label = css_label("", "hint", wrap=True)
        self.stage_label.set_no_show_all(True)
        self.phase_label = css_label("", "phase", wrap=True)
        self.phase_label.set_no_show_all(True)
        self.stage_bar = Gtk.ProgressBar()
        self.stage_bar.set_no_show_all(True)
        self.path_label = css_label("", "hint")
        self.path_label.set_no_show_all(True)
        self.path_label.set_selectable(True)
        self.path_label.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        for widget in (top_row, self.stage_label, self.phase_label, self.stage_bar, self.path_label):
            info.pack_start(widget, False, False, 0)

        actions = Gtk.Box(spacing=6, margin_top=2)
        self.stop_button = Gtk.Button(label="停止任務", sensitive=False)
        self.stop_button.get_style_context().add_class("destructive-action")
        self.stop_button.connect("clicked", self.confirm_stop)
        self.resume_button = Gtk.Button(label="↻ 續跑", sensitive=False)
        self.resume_button.get_style_context().add_class("suggested-action")
        self.resume_button.connect("clicked", self.resume_selected)
        self.open_button = Gtk.Button(label="開啟輸出資料夾", sensitive=False)
        self.open_button.connect("clicked", self.open_folder)
        self.delete_button = Gtk.Button(label="刪除紀錄", sensitive=False)
        self.delete_button.set_tooltip_text("只刪除這筆任務紀錄與暫存；已建好的地圖檔案會保留")
        self.delete_button.connect("clicked", self.confirm_delete)
        for button in (self.stop_button, self.resume_button, self.open_button):
            actions.pack_start(button, False, False, 0)
        actions.pack_end(self.delete_button, False, False, 0)
        info.pack_start(actions, False, False, 0)
        info.show_all()
        self.detail_info = info
        box.pack_start(info, False, False, 0)

        self.detail_tabs = Gtk.Notebook()
        self.detail_tabs.get_style_context().add_class("workflow")
        self.results_page = self._result_panel()
        self.log_page = self._log_panel()
        self.detail_tabs.append_page(self.results_page, Gtk.Label(label="進度與成果"))
        self.detail_tabs.append_page(self.log_page, Gtk.Label(label="執行日誌（技術人員）"))
        self.detail_tabs.connect("switch-page", self.on_detail_tab_changed)
        self.detail_tabs.show_all()
        for button in (self.stop_button, self.resume_button, self.delete_button):
            button.set_no_show_all(True)
        box.pack_start(self.detail_tabs, True, True, 0)
        return box

    def _result_panel(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=10)
        scroll.add(box)

        # Delivery banner (for export jobs)
        self.transfer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.transfer_box.get_style_context().add_class("banner-box")
        self.transfer_box.get_style_context().add_class("banner-good")
        self.transfer_hint = css_label("", "step", wrap=True)
        self.transfer_hint.set_selectable(True)
        self.transfer_box.pack_start(self.transfer_hint, False, False, 0)
        self.transfer_box.show_all()
        self.transfer_box.set_no_show_all(True)
        self.transfer_box.hide()
        box.pack_start(self.transfer_box, False, False, 0)

        # Approximate calibration notice
        self.calibration_warn = css_label(
            "⚠ 此地圖使用自動估算相機（未經驗證）。不要只憑 3D 外觀判斷定位準確，正式巡航前請先用實測影片驗證。",
            "warn", "readiness", "readiness-warn", wrap=True,
        )
        self.calibration_warn.set_no_show_all(True)
        box.pack_start(self.calibration_warn, False, False, 0)

        self.result_stack = Gtk.Stack()
        self.result_stack.set_hhomogeneous(False)
        self.result_stack.set_vhomogeneous(False)

        # 1) Plain hint page
        self.result_hint = css_label("選擇任務後，這裡會顯示即時進度或成果。", "hint", wrap=True)
        self.result_hint.set_valign(Gtk.Align.START)
        self.result_stack.add_named(self.result_hint, "hint")

        # 2) Friendly live progress page (shown while queued / running)
        prog_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        prog_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        prog_card.get_style_context().add_class("banner-box")
        prog_card.get_style_context().add_class("banner-info")
        self.progress_headline = css_label("正在準備執行…", "banner-title", wrap=True)
        self.progress_sub = css_label("", "hint", wrap=True)
        prog_card.pack_start(self.progress_headline, False, False, 0)
        prog_card.pack_start(self.progress_sub, False, False, 0)
        prog_box.pack_start(prog_card, False, False, 0)

        self.progress_steps_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.progress_steps_box.get_style_context().add_class("panel")
        self.progress_steps_box.get_style_context().add_class("panel-padding")
        prog_box.pack_start(self.progress_steps_box, False, False, 0)

        prog_box.pack_start(css_label(
            "提示：建圖與定位需要大量顯示卡運算，進度條左右移動代表正在密集計算中，並非當機。"
            "處理期間請勿關閉本視窗或讓電腦休眠。",
            "hint", wrap=True,
        ), False, False, 0)
        self.result_stack.add_named(prog_box, "progress")

        # 3) Friendly failure / stopped / interrupted diagnosis page
        diag_outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.diag_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=7)
        self.diag_card.get_style_context().add_class("banner-box")
        self.diag_card.get_style_context().add_class("banner-bad")
        self.diag_title = css_label("", "banner-title", wrap=True)
        self.diag_summary = css_label("", "notready", wrap=True)
        self.diag_steps = css_label("", "notready", wrap=True)
        self.diag_resume_preview = css_label("", "hint", wrap=True)
        self.diag_resume_preview.set_no_show_all(True)
        self.diag_snippet = css_label("", "hint", wrap=True)
        self.diag_snippet.set_selectable(True)
        self.diag_snippet.set_no_show_all(True)
        for w in (self.diag_title, self.diag_summary, self.diag_steps, self.diag_resume_preview, self.diag_snippet):
            self.diag_card.pack_start(w, False, False, 0)
        diag_actions = Gtk.Box(spacing=6, margin_top=4)
        self.diag_resume_btn = Gtk.Button(label="↻ 從上次進度續跑")
        self.diag_resume_btn.get_style_context().add_class("go")
        self.diag_resume_btn.connect("clicked", self.resume_selected)
        self.diag_copy_btn = Gtk.Button(label="複製報修資訊")
        self.diag_copy_btn.connect("clicked", self.copy_support_report)
        self.diag_check_btn = Gtk.Button(label="開啟系統檢查")
        self.diag_check_btn.connect("clicked", self.open_diagnostics)
        self.diag_log_btn = Gtk.Button(label="查看技術日誌")
        self.diag_log_btn.connect("clicked", lambda _b: self.show_detail_tab(self.log_page))
        for b in (self.diag_resume_btn, self.diag_copy_btn, self.diag_check_btn, self.diag_log_btn):
            diag_actions.pack_start(b, False, False, 0)
        self.diag_card.pack_start(diag_actions, False, False, 0)
        diag_outer.pack_start(self.diag_card, False, False, 0)
        self.result_stack.add_named(diag_outer, "diagnosis")

        # 4) Map / export / pack files + 3D inspector page
        self.file_store = Gtk.ListStore(str, str, str)
        files = Gtk.TreeView(model=self.file_store)
        files.set_tooltip_column(1)
        for index, (title, width) in enumerate((("輸出項目", 160), ("位置", 100), ("大小", 75))):
            renderer = Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.MIDDLE)
            column = Gtk.TreeViewColumn(title, renderer, text=index)
            column.set_min_width(width)
            column.set_expand(index == 1)
            column.set_resizable(True)
            files.append_column(column)
        files.connect("row-activated", self.open_result_row)

        map_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)

        # Map health card (show_all BEFORE set_no_show_all so child labels stay visible!)
        self.health_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        self.health_card.get_style_context().add_class("banner-box")
        self.health_headline = css_label("", "banner-title", wrap=True)
        self.health_detail = css_label("", "hint", wrap=True)
        self.health_card.pack_start(self.health_headline, False, False, 0)
        self.health_card.pack_start(self.health_detail, False, False, 0)
        self.health_card.show_all()
        self.health_card.set_no_show_all(True)
        self.health_card.hide()
        map_page.pack_start(self.health_card, False, False, 0)

        self.cloud_error = css_label("", "warn", wrap=True)
        self.cloud_error.set_no_show_all(True)
        map_page.pack_start(self.cloud_error, False, False, 0)

        self.viewer_frame = Gtk.Frame()
        self.viewer_frame.set_no_show_all(True)
        viewer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, margin=8)
        self.viewer = MapViewer()
        self.viewer.on_change = self.update_viewer_label

        view_header = Gtk.Box(spacing=6)
        view_header.pack_start(css_label("3D 地圖互動檢查", "step"), True, True, 0)
        self.approve_button = Gtk.Button(label="✓ 確認地圖可用")
        self.approve_button.set_no_show_all(True)
        self.approve_button.get_style_context().add_class("go")
        self.approve_button.set_tooltip_text("請先旋轉、放大點雲，確認地圖沒有明顯破碎或錯位。確認後才能巡航定位。")
        self.approve_button.connect("clicked", self.approve_current_map)
        view_header.pack_start(self.approve_button, False, False, 0)

        self.use_map_button = Gtk.Button(label="▶ 用此地圖巡航定位")
        self.use_map_button.set_no_show_all(True)
        self.use_map_button.get_style_context().add_class("go")
        self.use_map_button.connect("clicked", self.use_current_map)
        view_header.pack_start(self.use_map_button, False, False, 0)

        self.export_button = Gtk.Button(label="匯出場域 ZIP")
        self.export_button.set_tooltip_text("產生給定位電腦的一個 ZIP 檔，內含地圖與定位需要的全部資料")
        self.export_button.set_no_show_all(True)
        self.export_button.connect("clicked", self.export_current_map)
        view_header.pack_start(self.export_button, False, False, 0)

        big_button = Gtk.Button(label="全螢幕大視窗")
        big_button.get_style_context().add_class("pill-btn")
        big_button.set_tooltip_text("開啟大視窗仔細檢查 3D 點雲（也可點兩下檔名）")
        big_button.connect("clicked", lambda _b: self.open_big_viewer())
        view_header.pack_end(big_button, False, False, 0)
        viewer_box.pack_start(view_header, False, False, 0)

        self.connect_warn = css_label("", "warn", "readiness", "readiness-err", wrap=True)
        self.connect_warn.set_no_show_all(True)
        viewer_box.pack_start(self.connect_warn, False, False, 0)

        self.approval_label = css_label("", "hint", wrap=True)
        self.approval_label.set_no_show_all(True)
        viewer_box.pack_start(self.approval_label, False, False, 0)

        viewer_box.pack_start(_viewer_toolbar(self.viewer), False, False, 0)
        viewer_box.pack_start(self.viewer.box, False, False, 0)
        viewer_box.pack_start(
            css_label("操作：左鍵拖曳旋轉 · 雙擊設定中心 · 右鍵（或開啟移動模式）平移 · 滾輪縮放", "hint", wrap=True),
            False, False, 0,
        )
        self.viewer_label = css_label("", "hint", wrap=True)
        viewer_box.pack_start(self.viewer_label, False, False, 0)
        self.viewer_frame.add(viewer_box)
        viewer_box.show_all()
        map_page.pack_start(self.viewer_frame, False, False, 0)

        files_head = Gtk.Box(spacing=6)
        files_head.pack_start(css_label("產出檔案（點兩下即可開啟）", "step"), True, True, 0)
        map_page.pack_start(files_head, False, False, 0)
        file_scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.IN, min_content_height=92)
        file_scroll.add(files)
        map_page.pack_start(file_scroll, True, True, 0)
        self.result_stack.add_named(map_page, "files")

        self.approved_dir = None
        self.approved_engine = ""
        self.viewer_info: dict = {}
        self.viewer_source = ""
        self.viewer_path = None
        self.big_viewer = None

        # 5) Cruise results page
        cruise = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.cruise_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.cruise_card.get_style_context().add_class("banner-box")
        self.cruise_verdict = css_label("", "banner-title", wrap=True)
        self.cruise_summary = css_label("", "hint", wrap=True)
        self.coverage_bar = Gtk.ProgressBar(show_text=True)
        self.coverage_bar.set_no_show_all(True)
        self.cruise_card.pack_start(self.cruise_verdict, False, False, 0)
        self.cruise_card.pack_start(self.coverage_bar, False, False, 0)
        self.cruise_card.pack_start(self.cruise_summary, False, False, 0)
        cruise.pack_start(self.cruise_card, False, False, 0)

        self.plot_image = Gtk.Image()
        self.plot_holder = Gtk.ScrolledWindow(
            shadow_type=Gtk.ShadowType.IN, min_content_height=240, hscrollbar_policy=Gtk.PolicyType.NEVER
        )
        self.plot_holder.add(self.plot_image)
        self.plot_holder.show_all()
        self.plot_holder.set_no_show_all(True)
        self.plot_holder.connect("size-allocate", lambda _w, _a: self.redraw_plot())
        self.plot_empty = css_label(
            "這支巡航影片沒有成功計算出任何飛行位置。請確認影片拍攝在已建圖範圍內，且與建圖使用相同相機。",
            "hint", "empty-panel", wrap=True,
        )
        self.plot_empty.set_no_show_all(True)
        self.legend = css_label("", "hint", wrap=True)
        self.legend.set_no_show_all(True)
        cruise.pack_start(self.plot_holder, True, True, 0)
        cruise.pack_start(self.plot_empty, False, False, 0)
        cruise.pack_start(self.legend, False, False, 0)
        self.result_stack.add_named(cruise, "cruise")

        box.pack_start(self.result_stack, True, True, 0)
        return scroll

    def _log_panel(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=10)
        box.pack_start(
            css_label("這裡顯示系統底層的原始紀錄，供工程人員排查問題使用；一般操作看「進度與成果」即可。", "hint", wrap=True),
            False, False, 0,
        )
        log_head = Gtk.Box(spacing=6)
        copy_button = Gtk.Button(label="複製日誌")
        copy_button.set_tooltip_text("複製目前已載入的日誌內容")
        copy_button.connect("clicked", self.copy_log)
        log_head.pack_start(copy_button, False, False, 0)
        self.log_copy_support = Gtk.Button(label="複製報修資訊")
        self.log_copy_support.set_tooltip_text("一鍵複製任務摘要＋系統判斷＋最近日誌，方便貼給工程人員")
        self.log_copy_support.connect("clicked", self.copy_support_report)
        log_head.pack_start(self.log_copy_support, False, False, 0)
        self.open_log_button = Gtk.Button(label="開啟完整日誌", sensitive=False)
        self.open_log_button.set_tooltip_text("用系統應用程式開啟完整原始日誌檔")
        self.open_log_button.connect("clicked", self.open_full_log)
        log_head.pack_start(self.open_log_button, False, False, 0)
        self.autoscroll_check = Gtk.CheckButton(label="自動捲到最新")
        self.autoscroll_check.set_active(True)
        self.autoscroll_check.connect("toggled", self.on_autoscroll_toggled)
        log_head.pack_end(self.autoscroll_check, False, False, 0)
        box.pack_start(log_head, False, False, 0)

        self.log = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.log.get_style_context().add_class("log")
        self.log.set_left_margin(8)
        self.log.set_right_margin(8)
        self.log.set_top_margin(6)
        log_scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.IN, min_content_height=100)
        log_scroll.add(self.log)
        self.log_scroll = log_scroll
        box.pack_start(log_scroll, True, True, 0)
        return box

    def _copy_text(self, text: str, button: Gtk.Button | None = None, done_label: str = "✓ 已複製") -> None:
        Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).set_text(text, -1)
        if button is not None:
            orig = button.get_label()
            button.set_label(done_label)
            GLib.timeout_add(1800, lambda: button.set_label(orig) or False)

    def copy_log(self, button: Gtk.Button) -> None:
        buffer = self.log.get_buffer()
        self._copy_text(buffer.get_text(*buffer.get_bounds(), False), button)

    def copy_support_report(self, button: Gtk.Button) -> None:
        if not self.selected:
            return
        try:
            job = jobs.read_job(self.selected)
        except (OSError, ValueError):
            return
        self._copy_text(jobs.build_support_report(job), button, "✓ 已複製報修資訊")

    def open_full_log(self, _button: Gtk.Button) -> None:
        if self.selected:
            path = jobs.job_dir(self.selected) / "log.txt"
            if path.is_file():
                self.open_path(path)

    def open_path(self, path: Path) -> None:
        cmd = jobs.wsl_open_command(path)
        if cmd:
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError:
                pass
        try:
            Gio.AppInfo.launch_default_for_uri(path.resolve().as_uri(), None)
            return
        except (OSError, GLib.Error):
            pass
        try:
            subprocess.Popen(["xdg-open", str(path.resolve())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.INFO,
            buttons=Gtk.ButtonsType.NONE,
            text=f"無法自動開啟 {path.name}",
        )
        dialog.format_secondary_text(f"檔案位置：\n{path.resolve()}\n\n您可以複製路徑後手動開啟。")
        dialog.add_button("複製路徑", Gtk.ResponseType.APPLY)
        dialog.add_button("關閉", Gtk.ResponseType.CLOSE)
        if dialog.run() == Gtk.ResponseType.APPLY:
            Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).set_text(str(path.resolve()), -1)
        dialog.destroy()

    # ------------------------------------------------------------------------------------------ dialogs: guide & diagnostics
    def open_guide(self, _button=None) -> None:
        dialog = Gtk.Dialog(title="新手操作指南", transient_for=self, modal=True, destroy_with_parent=True)
        dialog.set_default_size(min(self.get_size()[0] - 40, 680), 500)
        html_manual = jobs.REPO / "docs/操作說明.html"
        if html_manual.is_file():
            open_manual = dialog.add_button("開啟完整圖文說明", Gtk.ResponseType.HELP)
            open_manual.set_tooltip_text(str(html_manual))
        dialog.add_button("我知道了", Gtk.ResponseType.CLOSE)

        tabs = Gtk.Notebook()
        tabs.get_style_context().add_class("workflow")

        def make_tab(sections: list[tuple[str, str]]) -> Gtk.Widget:
            sc = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
            inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin=14)
            for heading, body in sections:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
                card.get_style_context().add_class("panel")
                card.get_style_context().add_class("panel-padding")
                card.pack_start(css_label(heading, "step", wrap=True), False, False, 0)
                card.pack_start(css_label(body, "hint", wrap=True), False, False, 0)
                inner.pack_start(card, False, False, 0)
            sc.add(inner)
            return sc

        tabs.append_page(make_tab([
            ("第一步：加入影片並建立地圖",
             "切換到左側「① 建圖」，把無人機影片或整個資料夾拖進清單（或按按鈕選擇）。\n"
             "接著選好拍攝相機並打勾確認，取個任務名稱，按下「開始建圖」即可。"),
            ("第二步：在 3D 預覽檢查並確認地圖",
             "建圖完成後，右側會自動顯示 3D 點雲。\n"
             "用滑鼠旋轉、放大，或按上方「俯視」「側視」確認地形完整、沒有嚴重斷裂。\n"
             "確認沒問題後，按下「✓ 確認地圖可用」（沒確認的地圖不能用於巡航定位）。"),
            ("第三步：用新影片做巡航定位",
             "按下「▶ 用此地圖進行巡航定位」，或切到左側「② 巡航定位」分頁。\n"
             "選好已確認的地圖與新的飛行影片，按「開始巡航定位」，完成後即可看到定位覆蓋率與飛行航跡。"),
            ("第四步：匯出給其他電腦（需要時）",
             "若要把地圖搬到另一台電腦使用：\n"
             "• 原始版：地圖確認後按「匯出場域 ZIP」，把產出的「定位地圖_…zip」複製到定位電腦匯入，不必解壓縮。\n"
             "• MoGe-3 版：按「開啟輸出資料夾」，複製裡面的 localization/bundle 資料夾。"),
        ]), Gtk.Label(label="四步上手"))

        tabs.append_page(make_tab([
            ("飛行與拍攝要訣",
             "• 沿路線平穩飛行，讓前後畫面有明顯重疊；避免長時間只在原地自轉。\n"
             "• 多支影片之間要拍到共同地標，否則系統無法把它們接成同一張地圖。\n"
             "• 畫面左右保持水平（用雲台或穩定器），並拍到不同方向；歪斜超過幾度時，地圖無法匯出給定位電腦。\n"
             "• 避免整段畫面只拍天空、大面積反光水面或純白牆面。\n"
             "• 同一批建圖影片請使用同一台無人機與相同的錄影模式（勿混用不同相機或裁切模式）。"),
            ("電腦使用提醒",
             "• 建議影片格式：MP4 或 MOV。\n"
             "• 建圖時請關閉遊戲或其他會大量使用顯示卡的軟體。\n"
             "• 任務進行期間請勿讓電腦進入休眠或強制關閉黑色啟動視窗。"),
        ]), Gtk.Label(label="拍攝與準備"))

        tabs.append_page(make_tab([
            ("地圖（3D 點雲）", "系統從無人機影片自動重建出來的 3D 場景，建好一次之後就能重複拿來巡航定位。"),
            ("相機設定（標定檔）", "記錄無人機鏡頭視角與解析度的設定檔。選對相機，3D 地圖與定位才會準確。"),
            ("精細稠密模型", "把稀疏的 3D 骨架點補滿成更細緻的場景，看起來更逼真，但需要較多計算時間與硬碟空間。"),
            ("巡航定位與覆蓋率", "拿新拍攝的影片去比對已建好的地圖，算出每一刻飛到哪裡；覆蓋率越高代表定位越穩定。"),
            ("續跑", "若中途停止、中斷或失敗，按「續跑」會自動沿用已算完的步驟，不需全部重來。"),
        ]), Gtk.Label(label="名詞白話"))

        tabs.append_page(make_tab([
            ("任務顯示「失敗」怎麼辦？",
             "點選該任務，在「進度與成果」會看到系統自動翻譯的白話原因與建議做法。\n"
             "若是記憶體不足或臨時中斷，關閉其他軟體後按「↻ 續跑」即可。\n"
             "若需要工程人員協助，按「複製報修資訊」直接貼給工程人員即可。"),
            ("找不到「開始建圖」或按鈕不能按？",
             "請看「開始建圖」按鈕上方的提示框，它會明確告訴您還缺哪一步（例如還沒選相機、還沒打勾確認或任務名稱重複）。"),
            ("畫面顯示「建圖工具尚未安裝完成」？",
             "關閉程式，在終端機的 mapping 資料夾執行 bash 安裝.sh（可重複執行），完成後再開啟程式。"),
        ]), Gtk.Label(label="常見問題"))

        dialog.get_content_area().pack_start(tabs, True, True, 0)
        dialog.show_all()
        while True:
            resp = dialog.run()
            if resp == Gtk.ResponseType.HELP:
                self.open_path(html_manual)
            else:
                break
        dialog.destroy()

    def open_diagnostics(self, _button=None) -> None:
        dialog = Gtk.Dialog(title="系統環境檢查", transient_for=self, modal=True, destroy_with_parent=True)
        dialog.set_default_size(min(self.get_size()[0] - 40, 680), 460)
        copy = dialog.add_button("複製完整診斷報告", Gtk.ResponseType.APPLY)
        copy.set_sensitive(False)
        dialog.add_button("關閉", Gtk.ResponseType.CLOSE)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=12)
        summary_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        summary_box.get_style_context().add_class("banner-box")
        summary_box.get_style_context().add_class("banner-info")
        summary_lbl = css_label("正在檢查電腦環境、顯示卡與建圖工具，請稍候…", "banner-title", wrap=True)
        meta_lbl = css_label("", "hint", wrap=True)
        summary_box.pack_start(summary_lbl, False, False, 0)
        summary_box.pack_start(meta_lbl, False, False, 0)
        outer.pack_start(summary_box, False, False, 0)

        items_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        scroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
        scroll.add(items_box)
        outer.pack_start(scroll, True, True, 0)
        dialog.get_content_area().pack_start(outer, True, True, 0)

        report_holder = {"text": ""}
        flags = Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE
        cancel = Gio.Cancellable()

        def populate(data: dict) -> None:
            report_holder["text"] = data.get("report_text", "")
            ctx = summary_box.get_style_context()
            for c in ("banner-info", "banner-good", "banner-warn", "banner-bad"):
                ctx.remove_class(c)
            has_warn = any(i["status"] == "warn" for i in data.get("items", []))
            ctx.add_class("banner-bad" if not data.get("passed") else "banner-warn" if has_warn else "banner-good")
            summary_lbl.set_text(data.get("summary", ""))
            meta_pairs = data.get("meta", [])
            meta_lbl.set_text(" · ".join(f"{k}：{v}" for k, v in meta_pairs[:2]))
            for child in items_box.get_children():
                items_box.remove(child)
            icon_map = {"ok": ("✓ 正常", "diag-ok"), "warn": ("⚠ 建議留意", "diag-warn"), "fail": ("✕ 需處理", "diag-fail")}
            priority = {"fail": 0, "warn": 1, "ok": 2}
            ordered = sorted(data.get("items", []), key=lambda i: priority.get(i.get("status", "ok"), 2))
            for item in ordered:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
                card.get_style_context().add_class("panel")
                card.get_style_context().add_class("panel-padding")
                top = Gtk.Box(spacing=8)
                tag_txt, tag_cls = icon_map.get(item["status"], ("", "hint"))
                top.pack_start(css_label(tag_txt, tag_cls), False, False, 0)
                top.pack_start(css_label(item["label"], "step"), True, True, 0)
                card.pack_start(top, False, False, 0)
                card.pack_start(css_label(item["detail"], "hint", wrap=True), False, False, 0)
                if item.get("fix"):
                    card.pack_start(css_label("建議做法：" + item["fix"], "notready", wrap=True), False, False, 0)
                items_box.pack_start(card, False, False, 0)
            if data.get("missing_details"):
                exp = Gtk.Expander(label="缺少檔案明細（提供給工程人員）")
                details = "\n".join(f"{n}：\n  " + "\n  ".join(paths) for n, paths in data["missing_details"])
                det_lbl = css_label(details, "hint", wrap=True)
                det_lbl.set_selectable(True)
                exp.add(det_lbl)
                items_box.pack_start(exp, False, False, 0)
            items_box.show_all()
            copy.set_sensitive(bool(report_holder["text"]))

        def finished(proc, result):
            try:
                _, stdout, stderr = proc.communicate_utf8_finish(result)
            except GLib.Error as error:
                if cancel.is_cancelled():
                    return
                summary_lbl.set_text(f"檢查失敗：{error}")
                return
            if cancel.is_cancelled():
                return
            try:
                data = json.loads(stdout)
                populate(data)
            except ValueError:
                raw = (stdout or stderr or "無法取得診斷資料").strip()
                report_holder["text"] = raw
                summary_lbl.set_text("環境檢查已完成")
                items_box.pack_start(css_label(raw, "hint", wrap=True), False, False, 0)
                items_box.show_all()
                copy.set_sensitive(True)

        try:
            proc = Gio.Subprocess.new([sys.executable, str(jobs.REPO / "gui/diagnostics.py"), "--json"], flags)
            proc.communicate_utf8_async(None, cancel, finished)
        except GLib.Error as error:
            summary_lbl.set_text(f"無法執行檢查：{error}")

        dialog.show_all()
        while dialog.run() == Gtk.ResponseType.APPLY:
            Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).set_text(report_holder["text"], -1)
            copy.set_label("✓ 已複製報告")
        cancel.cancel()
        dialog.destroy()

    # ------------------------------------------------------------------------------------------ inputs
    def chooser_button(self, entry: Gtk.Entry, kind: str) -> Gtk.Button:
        button = Gtk.Button(label="選擇…")
        button.connect("clicked", lambda _b: self.choose(entry, kind))
        return button

    def choose(self, entry: Gtk.Entry, kind: str) -> None:
        path = self.choose_path(kind, entry.get_text().strip())
        if path:
            entry.set_text(path)

    def _remember_browse(self, path_str: str) -> None:
        try:
            p = Path(path_str).expanduser()
            folder = str(p if p.is_dir() else p.parent)
            if folder and Path(folder).is_dir():
                self.last_browse_dir = folder
                jobs.save_ui_prefs({"last_browse_dir": folder})
        except OSError:
            pass

    @staticmethod
    def _add_windows_folders(dialog: Gtk.FileChooserDialog) -> None:
        """Under WSL, offer the Windows folders in the side bar and start in Downloads."""
        folders = jobs.windows_folders()
        for folder in folders:
            dialog.add_shortcut_folder(str(folder))
        if folders:
            dialog.set_current_folder(str(folders[0]))

    def choose_path(self, kind: str, current: str = "") -> str | None:
        titles = {"folder": "選擇資料夾", "video": "選擇無人機影片", "json": "選擇相機設定檔（.json）"}
        action = Gtk.FileChooserAction.SELECT_FOLDER if kind == "folder" else Gtk.FileChooserAction.OPEN
        dialog = Gtk.FileChooserDialog(title=titles.get(kind, "請選擇"), parent=self, action=action)
        dialog.add_buttons("取消", Gtk.ResponseType.CANCEL, "選擇", Gtk.ResponseType.OK)
        self._add_windows_folders(dialog)
        if kind == "video":
            dialog.add_filter(self.video_file_filter())
        elif kind == "json":
            flt = Gtk.FileFilter()
            flt.set_name("相機設定檔 (JSON)")
            flt.add_pattern("*.json")
            flt.add_pattern("*.JSON")
            dialog.add_filter(flt)
        start_at = current if current and Path(current).expanduser().exists() else self.last_browse_dir
        if start_at and Path(start_at).expanduser().exists():
            p = Path(start_at).expanduser()
            if p.is_dir():
                dialog.set_current_folder(str(p))
            else:
                dialog.set_filename(str(p))
        path = dialog.get_filename() if dialog.run() == Gtk.ResponseType.OK else None
        dialog.destroy()
        if path:
            self._remember_browse(path)
        return path

    def on_single_drop(self, entry: Gtk.Entry, _context, _x, _y, data, _info, _time, kind: str) -> None:
        for uri in data.get_uris() or ():
            local = Gio.File.new_for_uri(uri).get_path()
            if not local:
                continue
            path = Path(local)
            if kind == "folder" and path.is_dir():
                entry.set_text(local)
                self._remember_browse(local)
                return
            if kind == "video" and path.is_file() and path.suffix.lower() in jobs.VIDEO_EXT:
                entry.set_text(local)
                self._remember_browse(local)
                return

    def import_camera(self, _button: Gtk.Button) -> None:
        path = self.choose_path("json")
        if path is None:
            return
        try:
            profile = jobs.import_camera_profile(Path(path))
        except (OSError, ValueError) as error:
            self.error(f"無法匯入相機設定檔：{error}\n\n請確認匯入的是工程人員提供的有效相機 JSON 檔。")
            return
        self.refresh_camera_choices(str(profile))
        self.schedule_readiness()

    def calibrate_camera(self, _button: Gtk.Button) -> None:
        path = self.choose_path("video")
        if path is None:
            return
        self.calibrate_button.set_sensitive(False)
        self.camera_note.set_text("校正中，約需 1～3 分鐘…")

        def finish(profile: Path | None, message: str) -> bool:
            self.calibrate_button.set_sensitive(True)
            if profile is None:
                self.on_camera_batch_changed()
                self.error(f"相機校正沒有成功：{message}")
            else:
                self.refresh_camera_choices(str(profile))
            return False

        def work() -> None:
            try:
                GLib.idle_add(finish, jobs.calibrate_camera(Path(path)), "")
            except (OSError, ValueError) as error:
                GLib.idle_add(finish, None, str(error))

        threading.Thread(target=work, name="camera-calibration", daemon=True).start()

    def refresh_camera_choices(self, selected: str = "") -> None:
        combo = self.calibration_pick
        combo.remove_all()
        combo.append("", "請選擇無人機相機設定…")
        combo.append(str(jobs.BUILTIN_CAMERA_PROFILE), "內建預設 · Parrot ANAFI（1280×720）")
        for path in sorted(jobs.camera_profiles_dir().glob("*.json")):
            combo.append(str(path), jobs.camera_profile_summary(path))
        if self.engine == "moge3":
            combo.append("auto", "自動估算（不確定機型時試建用）")
        if not combo.set_active_id(selected):
            combo.set_active(0)

    def _display_video_entry(self, raw_path: str) -> str:
        p = Path(raw_path)
        prefix = "[資料夾] " if p.is_dir() else ""
        parent = p.parent.name
        return f"{prefix}{p.name}（{parent}）" if parent else f"{prefix}{p.name}"

    def on_video_batch_changed(self, *_args) -> None:
        self.on_camera_batch_changed()
        entries = [row[0] for row in self.video_store]
        if entries and self.name_auto:
            self._apply_suggested_name()
        self._schedule_video_inspection(entries)

    def _schedule_video_inspection(self, entries: list[str]) -> None:
        key = tuple(entries)
        if key == self.inspect_key:
            return
        self.inspect_key = key
        self.video_inspection = None
        if self.inspect_future is not None:
            self.inspect_future.cancel()
            self.inspect_future = None
        if not entries:
            self.video_meta_label.hide()
            self.video_warn_label.hide()
            return
        self.video_meta_label.set_text("正在檢查影片解析度與長度…")
        self.video_meta_label.show()
        self.video_warn_label.hide()
        future = self.inspect_pool.submit(jobs.inspect_videos, list(entries))
        self.inspect_future = future
        future.add_done_callback(lambda done: GLib.idle_add(self._finish_video_inspection, done, key))

    def _finish_video_inspection(self, future, key: tuple[str, ...]) -> bool:
        if key != self.inspect_key:
            return False
        self.inspect_future = None
        try:
            info = future.result()
        except Exception:
            self.video_meta_label.hide()
            return False
        self.video_inspection = info
        parts = [f"共 {info['count']} 部影片"]
        if info.get("total_duration"):
            parts.append(f"總長 {format_duration(info['total_duration'])}")
        res = info.get("resolutions") or []
        if len(res) == 1:
            parts.append(f"{res[0][0]}×{res[0][1]}")
        elif len(res) > 1:
            parts.append("多種解析度")
        if info.get("total_bytes"):
            parts.append(jobs.human(info["total_bytes"]))
        self.video_meta_label.set_text(" · ".join(parts))
        self.video_meta_label.show()
        self._refresh_video_compat_warnings()
        return False

    def _refresh_video_compat_warnings(self) -> None:
        profile = self.calibration_pick.get_active_id() or ""
        warnings = jobs.check_video_camera_compatibility(self.video_inspection, profile)
        if warnings:
            self.video_warn_label.set_text("\n".join(f"⚠ {w['message']}" for w in warnings))
            self.video_warn_label.show()
        else:
            self.video_warn_label.hide()

    def on_camera_batch_changed(self, *_args) -> None:
        self.camera_confirm.set_active(False)
        selected = self.calibration_pick.get_active_id()
        if selected == "auto":
            text = "將由系統自動估算鏡頭參數（僅供試建）；正式巡航前請先用實測影片驗證。"
        elif selected == str(jobs.BUILTIN_CAMERA_PROFILE):
            text = "使用內建 Parrot ANAFI 河濱標定；若為其他機型請匯入對應相機檔。"
        elif selected:
            text = "已選用匯入的相機設定，請確認與這批影片為相同錄影模式。"
        else:
            text = "請先選相機設定；清單裡沒有的相機請按「校正新相機…」。不同機型請分批建圖。"
        self.camera_note.set_text(text)
        self._refresh_video_compat_warnings()
        self.schedule_readiness()

    def on_name_edited(self, _entry: Gtk.Entry) -> None:
        if not getattr(self, "_setting_name", False):
            self.name_auto = False

    def on_out_changed(self, _entry: Gtk.Entry) -> None:
        out_val = self.out.get_text().strip()
        if out_val and Path(out_val).expanduser().is_dir():
            jobs.save_ui_prefs({"out_dir": out_val})

    def _apply_suggested_name(self, force: bool = False) -> None:
        if not force and not self.name_auto:
            return
        videos = [row[0] for row in self.video_store]
        suggested = jobs.suggest_map_name(self.out.get_text(), self.engine, videos=videos)
        self._setting_name = True
        try:
            self.name.set_text(suggested)
        finally:
            self._setting_name = False
        self.name_auto = True

    def on_fix_duplicate_name(self, _button: Gtk.Button) -> None:
        if not self._fix_name_suggestion:
            return
        self._setting_name = True
        try:
            self.name.set_text(self._fix_name_suggestion)
        finally:
            self._setting_name = False
        self.name_auto = False
        self.schedule_readiness()

    def add_video_entries(self, paths: Iterable[str | None]) -> int:
        existing = {row[0] for row in self.video_store}
        count = 0
        for path in paths:
            if path and path not in existing:
                self.video_store.append([path, self._display_video_entry(path)])
                existing.add(path)
                count += 1
        return count

    def on_video_drop(self, _widget, _context, _x, _y, data, _info, _time) -> None:
        paths = []
        for uri in data.get_uris() or ():
            local = Gio.File.new_for_uri(uri).get_path()
            if not local:
                continue
            path = Path(local)
            if path.is_dir() or (path.suffix.lower() in jobs.VIDEO_EXT and path.is_file()):
                paths.append(local)
        added = self.add_video_entries(paths)
        message = (f"已加入 {added} 項；重複或不支援的項目已自動略過。"
                   if added else "沒有加入新項目；請拖入本機影片檔（MP4／MOV）或資料夾。")
        self.video_feedback.set_text(message)
        self.video_feedback.show()

    @staticmethod
    def video_file_filter() -> Gtk.FileFilter:
        flt = Gtk.FileFilter()
        flt.set_name("無人機影片 (MP4, MOV, MKV, AVI)")
        for ext in sorted(jobs.VIDEO_EXT):
            flt.add_pattern(f"*{ext}")
            flt.add_pattern(f"*{ext.upper()}")
        return flt

    def add_folder(self, _button=None) -> None:
        dialog = Gtk.FileChooserDialog(title="選擇影片資料夾", parent=self, action=Gtk.FileChooserAction.SELECT_FOLDER)
        dialog.add_buttons("取消", Gtk.ResponseType.CANCEL, "加入資料夾", Gtk.ResponseType.OK)
        self._add_windows_folders(dialog)
        if self.last_browse_dir and Path(self.last_browse_dir).is_dir():
            dialog.set_current_folder(self.last_browse_dir)
        if dialog.run() == Gtk.ResponseType.OK:
            chosen = dialog.get_filename()
            if chosen:
                self._remember_browse(chosen)
                self.add_video_entries([chosen])
        dialog.destroy()

    def add_files(self, _button=None) -> None:
        dialog = Gtk.FileChooserDialog(title="選擇建圖影片", parent=self, action=Gtk.FileChooserAction.OPEN)
        dialog.add_buttons("取消", Gtk.ResponseType.CANCEL, "加入影片", Gtk.ResponseType.OK)
        self._add_windows_folders(dialog)
        dialog.set_select_multiple(True)
        dialog.add_filter(self.video_file_filter())
        if self.last_browse_dir and Path(self.last_browse_dir).is_dir():
            dialog.set_current_folder(self.last_browse_dir)
        if dialog.run() == Gtk.ResponseType.OK:
            chosen = dialog.get_filenames()
            if chosen:
                self._remember_browse(chosen[0])
                self.add_video_entries(chosen)
        dialog.destroy()

    def remove_videos(self, _button=None) -> None:
        model, paths = self.video_view.get_selection().get_selected_rows()
        if not paths:
            return
        for ref in [Gtk.TreeRowReference.new(model, p) for p in paths]:
            model.remove(model.get_iter(ref.get_path()))

    def on_engine_toggled(self, radio: Gtk.RadioButton, key: str) -> None:
        if radio.get_active() and key != self.engine:
            if self.map_pick.get_active_id():
                self.map_dir.set_text("")
            self.engine = key
            jobs.save_ui_prefs({"engine": key})
            self.on_engine_changed()

    def on_engine_changed(self) -> None:
        for key, radio in self.radios.items():
            if radio.get_active() != (key == self.engine):
                radio.set_active(key == self.engine)
        original = self.engine == "original"
        self.refresh_camera_choices(self.calibration_pick.get_active_id() or "")
        if hasattr(self, "engine_hint"):
            self.engine_hint.set_text(
                "原始版：需指定相機檔；地圖確認後可匯出「場域 ZIP」搬到另一台電腦。"
                if original else
                "MoGe-3：內含稀疏＋精細稠密模型與定位包，不確定相機時也可先自動估算。"
            )
        if hasattr(self, "dense_check"):
            self.dense_check.set_active(self._dense_default())
        self.refresh_map_choices()
        self.schedule_readiness()

    def _dense_default(self) -> bool:
        return self.engine == "moge3" or jobs.mvs_weights() is not None

    def on_map_pick(self, combo: Gtk.ComboBoxText) -> None:
        path = combo.get_active_id()
        if path and path != self.map_dir.get_text():
            self.map_dir.set_text(path)

    def on_map_path_changed(self, entry: Gtk.Entry) -> None:
        path = entry.get_text()
        if path != self.map_pick.get_active_id() and not self.map_pick.set_active_id(path):
            self.map_pick.set_active_id("")

    def goto_unapproved_map(self, _button: Gtk.Button) -> None:
        job_id = self._unapproved_map_job_id
        if not job_id or job_id not in self.job_listing:
            return
        if not self.job_matches(self.job_listing[job_id]):
            self.job_search.set_text("")
            self.job_filter.set_active_id("all")
        self.rebuild_job_list(preferred=job_id)
        self.show_detail_tab(self.results_page)
        self.set_compact_page(True)

    def refresh_map_choices(self) -> None:
        entries = {}
        for job in self.job_listing.values():
            if job["kind"] == "map" and job["status"] == "done" and job["engine"] == self.engine:
                path = job["result_dir"]
                if path and Path(path).is_dir() and path not in entries:
                    approved, _ = jobs.is_map_approved(path)
                    entries[path] = (approved, job["name"])
        if entries != self.cruise_maps:
            self.cruise_maps = entries
            self.map_pick.remove_all()
            self.map_pick.append("", MAP_PICK_PROMPT if entries else "尚無此模式的建圖紀錄")
            self.map_pick.set_sensitive(bool(entries))
            for path, (approved, name) in sorted(entries.items(), key=lambda item: not item[1][0]):
                tag = "✓ 已確認" if approved else "○ 待檢查"
                self.map_pick.append(path, f"{tag} · {name}")
        path = self.map_dir.get_text().strip()
        if not path:
            path = next((p for p, (approved, _) in entries.items() if approved), "")
            if path:
                self.map_dir.set_text(path)
        if not self.map_pick.set_active_id(path):
            self.map_pick.set_active_id("")

    # ------------------------------------------------------------------------------------------ readiness
    def map_request(self) -> dict:
        profile = self.calibration_pick.get_active_id()
        return {
            "kind": "map", "engine": self.engine, "name": self.name.get_text(),
            "videos": [row[0] for row in self.video_store], "out": self.out.get_text(),
            "intrinsics": profile if profile and profile != "auto" else "",
            "camera_profile": self.calibration_pick.get_active_text() if profile else "",
            "camera_confirmed": self.camera_confirm.get_active(),
            "auto_calibrate": profile == "auto", "dense": self.dense_check.get_active(),
        }

    def cruise_request(self) -> dict:
        return {
            "kind": "cruise", "engine": self.engine,
            "map": self.map_dir.get_text(), "video": self.query.get_text(), "route": self.route.get_text(),
        }

    def _show_readiness(self, box: Gtk.Box, label: Gtk.Label, ready: bool, message: str, button: Gtk.Button, *, level: str = "") -> None:
        bctx = box.get_style_context()
        for c in ("readiness-ok", "readiness-warn", "readiness-err"):
            bctx.remove_class(c)
        if ready:
            bctx.add_class("readiness-ok")
            prefix = "✓ "
        elif level == "err":
            bctx.add_class("readiness-err")
            prefix = "✕ "
        else:
            bctx.add_class("readiness-warn")
            prefix = "○ "
        label.set_text(prefix + message)
        lctx = label.get_style_context()
        lctx.remove_class("ready")
        lctx.remove_class("notready")
        lctx.add_class("ready" if ready else "notready")
        button.set_sensitive(ready)

    def schedule_readiness(self, *_args) -> bool:
        if self.readiness_source:
            GLib.source_remove(self.readiness_source)
        self.start_map_button.set_sensitive(False)
        self.start_cruise_button.set_sensitive(False)
        self.readiness_source = GLib.timeout_add(150, self.update_readiness)
        return False

    def update_readiness(self) -> bool:
        """Update live step badges, hints, disk space and start-button readiness."""
        self.readiness_source = 0
        request = self.map_request()
        count = len(request["videos"])
        set_step_done(self.map_badge1, self.map_step1, "1",
                      f"加入建圖影片（已選 {count} 項）" if count else "加入建圖影片", bool(count))

        cam_chosen = bool(self.calibration_pick.get_active_id())
        cam_done = cam_chosen and self.camera_confirm.get_active()
        set_step_done(self.map_badge2, self.map_step2, "2", "選擇拍攝相機", cam_done)

        raw_name = request["name"].strip()
        taken = jobs.map_output_status(request["out"], jobs._map_name(raw_name, self.engine)) if raw_name else None
        name_ok = bool(raw_name) and not taken and bool(request["out"].strip())
        set_step_done(self.map_badge3, self.map_step3, "3", "任務命名與選項", name_ok)

        norm_note = jobs.name_normalization_warning(raw_name, self.engine)
        if norm_note:
            self.name_note.set_text(norm_note)
            self.name_note.show()
        else:
            self.name_note.hide()

        # Storage summary + free disk space
        out_path = Path(request["out"].strip() or ".").expanduser()
        free_gib = jobs.disk_free_gib(request["out"])
        dense_txt = "含精細稠密模型" if request["dense"] else "標準稀疏地圖（較快）"
        if free_gib is not None:
            space_txt = f"剩餘 {free_gib:.1f} GB" + ("（空間偏低！）" if free_gib < 15.0 else "")
            self.storage_summary.set_text(f"儲存至：{out_path.name or str(out_path)}（{space_txt}）· {dense_txt}")
        else:
            self.storage_summary.set_text(f"儲存至：{out_path} · {dense_txt}")

        # Map readiness + 1-click auto-rename button if duplicate
        self._fix_name_suggestion = None
        self.fix_name_button.hide()
        map_level = ""
        if self.submitting:
            waiting = (False, "正在準備任務，請稍候…")
            map_state = cruise_state = waiting
        elif not self.engines[self.engine]["ready"]:
            map_state = cruise_state = (False, "建圖引擎尚未安裝完成：請關閉程式，執行 bash 安裝.sh 後再開啟")
            map_level = "err"
        else:
            map_state = jobs.validate_map_request(request)
            if taken:
                map_level = "err"
                sugg = jobs.suggest_map_name(request["out"], self.engine, preferred=raw_name)
                self._fix_name_suggestion = sugg
                self.fix_name_button.set_label(f"改用「{sugg}」")
                self.fix_name_button.show()
            cruise_state = jobs.validate_cruise_request(self.cruise_request())

        self._show_readiness(self.map_readiness_box, self.map_readiness, *map_state, self.start_map_button, level=map_level)

        # Cruise step badges + direct "inspect unapproved map" shortcut
        creq = self.cruise_request()
        map_path = Path(creq["map"]).expanduser() if creq["map"].strip() else None
        map_exists = bool(map_path and map_path.is_dir())
        map_approved = bool(map_exists and jobs.is_map_approved(map_path)[0])
        set_step_done(self.cruise_badge1, self.cruise_step1, "1", "選擇已確認的地圖", map_approved)

        vid_ok = bool(creq["video"].strip() and Path(creq["video"]).expanduser().is_file())
        set_step_done(self.cruise_badge2, self.cruise_step2, "2", "選擇巡航影片", vid_ok)

        self._unapproved_map_job_id = None
        self.goto_inspect_button.hide()
        if map_exists and not map_approved:
            self.map_pick_hint.set_text("這張地圖尚未完成 3D 檢查確認，確認後才能開始巡航定位。")
            for j in self.job_listing.values():
                if j["kind"] == "map" and j["status"] == "done" and j.get("result_dir"):
                    try:
                        if Path(j["result_dir"]).resolve() == map_path.resolve():
                            self._unapproved_map_job_id = j["id"]
                            self.goto_inspect_button.show()
                            break
                    except OSError:
                        pass
        elif map_approved:
            self.map_pick_hint.set_text("✓ 這張地圖已通過 3D 檢查，可以進行巡航定位。")
        else:
            self.map_pick_hint.set_text("從上方選已建好的地圖，或拖入建圖資料夾（需先在右側 3D 預覽按確認）。")

        cruise_level = "err" if (not self.engines[self.engine]["ready"] or (map_exists and not map_approved)) else ""
        self._show_readiness(self.cruise_readiness_box, self.cruise_readiness, *cruise_state, self.start_cruise_button, level=cruise_level)
        return False

    # ------------------------------------------------------------------------------------------ actions
    def error(self, message: str) -> None:
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK, text=message,
        )
        dialog.run()
        dialog.destroy()

    def submit(self, request: dict) -> None:
        if self.submitting or self.closing:
            return
        self.submitting = True
        self.resume_button.set_sensitive(False)
        self.schedule_readiness()
        self.task_summary.set_text("正在準備任務…")
        threading.Thread(target=self.prepare_job, args=(request,), daemon=True).start()

    def prepare_job(self, request: dict) -> None:
        try:
            job = jobs.create_job(request)
        except Exception as error:
            traceback.print_exc()
            GLib.idle_add(self.finish_submission, None, str(error))
        else:
            GLib.idle_add(self.finish_submission, job, None)

    def finish_submission(self, job: dict | None, error: str | None) -> None:
        self.submitting = False
        self.signature = None
        if job is not None and not self.job_matches(job):
            self.job_search.set_text("")
            self.job_filter.set_active_id("all")
        self.tick(preferred=job["id"] if job else None)
        if job:
            if job.get("kind") == "map" and not job.get("request", {}).get("_resume"):
                self._apply_suggested_name(force=True)
            self.show_detail_tab(self.results_page)
            self.set_compact_page(True)
        if error is not None:
            self.error(error)

    def start_map(self, _button=None) -> None:
        self.submit(self.map_request())

    def start_cruise(self, _button=None) -> None:
        self.submit(self.cruise_request())

    def resume_selected(self, _button=None) -> None:
        if not self.selected:
            return
        try:
            job = jobs.read_job(self.selected)
        except (OSError, ValueError):
            return
        if job.get("status") not in ("failed", "stopped", "interrupted"):
            return
        self.submit(jobs.resume_request(job))

    def confirm_delete(self, _button=None) -> None:
        if not self.selected:
            return
        try:
            job = jobs.read_job(self.selected)
        except (OSError, ValueError):
            return
        if job.get("status") not in ("done", "failed", "stopped", "interrupted"):
            return
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.YES_NO,
            text=f"確定要刪除「{job.get('name', '')}」這筆任務紀錄嗎？",
        )
        dialog.format_secondary_text("這只會清除任務清單中的紀錄與日誌，已建好的地圖檔案會安全保留，不會被刪除。")
        answer = dialog.run()
        dialog.destroy()
        if answer != Gtk.ResponseType.YES:
            return
        try:
            jobs.delete_job(job["id"])
        except (OSError, ValueError) as error:
            self.error(str(error))
            return
        self.tick()

    def confirm_stop(self, _button=None) -> None:
        if not self.selected:
            return
        try:
            job = jobs.read_job(self.selected)
        except (OSError, ValueError):
            return
        status = job["status"]
        if status not in ("queued", "running") or job.get("stop_requested"):
            return
        queued = status == "queued"
        action = "取消排隊的任務" if queued else "停止執行中的任務"
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.YES_NO,
            text=f"確定要{action}「{job.get('name', '')}」嗎？",
        )
        if queued:
            dialog.format_secondary_text("取消後不會開始執行；若確認前剛好已啟動，則會停止該任務。")
        else:
            dialog.format_secondary_text("已完成的階段進度會自動保留，之後隨時可按「續跑」接著完成。")
        answer = dialog.run()
        dialog.destroy()
        if answer == Gtk.ResponseType.YES:
            try:
                jobs.stop_job(job["id"])
            except (OSError, ValueError) as error:
                self.error(str(error))
            self.tick()

    def open_folder(self, _button=None) -> None:
        if self.selected:
            try:
                result = jobs.read_job(self.selected).get("result_dir")
            except (OSError, ValueError):
                return
            if result:
                path = Path(result)
                folder = path.parent if path.is_file() else path
                if folder.is_dir():
                    self.open_path(folder)

    def open_result_row(self, _view: Gtk.TreeView, path: Gtk.TreePath, _column) -> None:
        row = self.file_store[path]
        target = row[1]
        if not target or not Path(target).exists():
            return
        if target.lower().endswith(".ply"):
            self.view_result_cloud(row[0], Path(target))
            return
        self.open_path(Path(target))

    def view_result_cloud(self, label: str, path: Path) -> None:
        if path == self.viewer_path and self.cloud_preview is not None:
            self.open_big_viewer()
        else:
            self.request_cloud(label, path, enlarge=True)

    def clear_cloud(self) -> None:
        if self.cloud_future is not None:
            self.cloud_future.cancel()
            self.cloud_future = None
        self.viewer_path = None
        self.cloud_preview = None
        self.viewer_info = {}
        self.viewer_source = ""
        self.viewer_frame.hide()

    def request_cloud(self, label: str, path: Path, *, enlarge: bool = False) -> None:
        self.clear_cloud()
        self.cloud_error.get_style_context().remove_class("warn")
        self.cloud_error.get_style_context().add_class("hint")
        self.cloud_error.set_text(f"正在載入 3D 預覽（{path.name}）…")
        self.cloud_error.show()
        future = self.cloud_pool.submit(jobs.CloudPreview.read, path)
        self.cloud_future = future
        future.add_done_callback(lambda done: GLib.idle_add(self.finish_cloud, done, label, path, enlarge))

    def finish_cloud(self, future, label: str, path: Path, enlarge: bool) -> bool:
        if future is not self.cloud_future:
            return False
        self.cloud_future = None
        try:
            cloud = future.result()
        except Exception as error:
            traceback.print_exc()
            self.cloud_error.get_style_context().remove_class("hint")
            self.cloud_error.get_style_context().add_class("warn")
            self.cloud_error.set_text(f"無法顯示 3D 預覽（{path.name}）：{error}")
            return False
        self.cloud_preview = cloud
        self.viewer_source = f"{label}（{path.name}）"
        self.viewer_path = path
        self.viewer.set_cloud(cloud)
        self.viewer_info = self.viewer.info()
        self.cloud_error.hide()
        self.viewer_frame.show()
        self.refresh_approval_ui()
        if enlarge:
            self.open_big_viewer()
        return False

    def open_big_viewer(self) -> None:
        if self.cloud_preview is None:
            return
        if self.big_viewer is None:
            self.big_viewer = MapViewerWindow()
            self.big_viewer.connect("destroy", self.on_big_viewer_closed)
        self.big_viewer.open_cloud(self.viewer_source, self.cloud_preview)

    def on_big_viewer_closed(self, _window) -> None:
        self.big_viewer = None

    def on_close(self, *_args) -> bool:
        if self.submitting or self.closing:
            return True
        if jobs.active_count():
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION, buttons=Gtk.ButtonsType.YES_NO,
                text="目前還有任務正在執行或排隊中，確定要關閉程式嗎？",
            )
            dialog.format_secondary_text("關閉前會先安全停止任務；已完成的進度會保留，下次開啟可再續跑。")
            answer = dialog.run()
            dialog.destroy()
            if answer == Gtk.ResponseType.YES:
                self.closing = True
                self.task_summary.set_text("正在安全停止任務…")
                self.set_sensitive(False)
                threading.Thread(target=self.stop_for_close, daemon=True).start()
            return True
        self.clear_cloud()
        self.cloud_pool.shutdown(wait=False, cancel_futures=True)
        self.inspect_pool.shutdown(wait=False, cancel_futures=True)
        jobs.release_gui_lock()
        Gtk.main_quit()
        return False

    def stop_for_close(self) -> None:
        try:
            jobs.stop_all()
        except Exception as error:
            traceback.print_exc()
            GLib.idle_add(self.finish_close, str(error))
        else:
            GLib.idle_add(self.finish_close, None)

    def finish_close(self, error: str | None) -> None:
        self.closing = False
        self.set_sensitive(True)
        if error:
            self.signature = None
            self.tick()
            self.error(f"無法停止所有任務：{error}")
        else:
            self.close()

    # ------------------------------------------------------------------------------------------ job view
    def reset_selection(self, job_id: str | None) -> None:
        self.selected = job_id
        self.log_offset = None
        self.log_complete = False
        self.open_log_button.set_sensitive(False)
        self.shown = None
        self.log.get_buffer().set_text("")
        self.show_result(None)
        self.show_detail_tab(self.results_page)
        if job_id is None:
            self.title_label.set_text("尚未選擇任務")
            self.title_label.set_tooltip_text(None)
            self.status_label.set_text("在左側建立任務，或從上方選擇紀錄。")
            for widget in (self.stage_label, self.phase_label, self.stage_bar, self.path_label):
                widget.hide()
            for button in (self.stop_button, self.resume_button, self.open_button, self.delete_button):
                button.set_sensitive(False)

    def show_detail_tab(self, page: Gtk.Widget) -> None:
        self.detail_tabs.set_current_page(self.detail_tabs.page_num(page))

    def on_detail_tab_changed(self, _tabs, page, _index) -> None:
        if page is self.log_page and self.autoscroll:
            GLib.idle_add(self.scroll_log_to_end)

    def on_autoscroll_toggled(self, button: Gtk.CheckButton) -> None:
        self.autoscroll = button.get_active()
        if self.autoscroll:
            GLib.idle_add(self.scroll_log_to_end)

    def scroll_log_to_end(self) -> bool:
        if self.autoscroll and self.log_page.get_mapped():
            adjustment = self.log_scroll.get_vadjustment()
            adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
        return False

    def on_select(self, selection: Gtk.TreeSelection) -> None:
        model, tree_iter = selection.get_selected()
        if tree_iter:
            job_id = model[tree_iter][0]
            if job_id != self.selected:
                self.reset_selection(job_id)
                self.update_detail(self.job_listing[job_id])

    def job_matches(self, job: dict) -> bool:
        status = job["status"]
        scope = self.job_filter.get_active_id()
        if ((scope == "active" and status not in ("queued", "running"))
                or (scope == "done" and status != "done")
                or (scope == "attention" and status not in ("failed", "stopped", "interrupted"))):
            return False
        name = f"{job.get('name', '')} {KIND_NAME.get(job['kind'], job['kind'])}".casefold()
        return all(term in name for term in self.job_search.get_text().casefold().split())

    def on_empty_action(self, _button) -> None:
        if self.job_listing:
            self.job_filter.set_active_id("all")
            self.job_search.set_text("")
        else:
            self.set_compact_page(False)
            self.workflow.set_current_page(0)
            self.add_files()

    def on_job_filter(self, _widget) -> None:
        if self.signature is not None:
            self.rebuild_job_list()
            if self.selected:
                self.update_detail(self.job_listing[self.selected])

    def _task_status_display(self, job: dict) -> tuple[str, str]:
        status = job["status"]
        if job.get("stop_requested") and status == "running":
            return "停止中…", "#9a6700"
        if status == "done" and job.get("kind") == "map" and job.get("result_dir"):
            approved, _ = jobs.is_map_approved(job["result_dir"])
            return ("✓ 已確認", "#1a7f37") if approved else ("待 3D 檢查", "#0969da")
        return STATUS.get(status, status), STATUS_COLOR.get(status, "#333333")

    def rebuild_job_list(self, preferred: str | None = None) -> None:
        rows = [job for job in self.job_listing.values() if self.job_matches(job)]
        target = preferred or self.selected
        if not any(j["id"] == target for j in rows):
            fallback = next((j for j in rows if j["status"] == "running"), None)
            if fallback is None:
                fallback = next((j for j in rows if j["status"] == "queued"), rows[0] if rows else None)
            target = fallback["id"] if fallback else None
        if target != self.selected:
            self.reset_selection(target)
        self.job_store.clear()
        selection = self.job_view.get_selection()
        for job in rows:
            status_txt, status_col = self._task_status_display(job)
            row = self.job_store.append([
                job["id"], job.get("name", ""), KIND_NAME.get(job["kind"], job["kind"]),
                status_txt, time.strftime("%m-%d %H:%M", time.localtime(job["created"])), status_col,
            ])
            if job["id"] == target:
                selection.select_iter(row)
                self.job_view.scroll_to_cell(self.job_store.get_path(row))
        self.task_filters.set_no_show_all(not self.job_listing)
        self.task_filters.set_visible(bool(self.job_listing))
        if not rows:
            has_any = bool(self.job_listing)
            self.empty_action.set_label("清除篩選條件" if has_any else "立即加入建圖影片…")
            self.empty_terrain.set_no_show_all(has_any)
            self.empty_terrain.set_visible(not has_any)
            self.empty_flow.set_no_show_all(has_any)
            self.empty_flow.set_visible(not has_any)
            self.empty_guide_button.set_no_show_all(has_any)
            self.empty_guide_button.set_visible(not has_any)
            self.empty_title.set_text("找不到符合條件的任務" if has_any else "歡迎使用無人機地圖工作台")
            self.empty_hint.set_text(
                "試試其他關鍵字，或切換回「所有狀態」。" if has_any
                else "不用打任何指令，只要四個步驟就能完成 3D 建圖與巡航定位。"
            )
        self.job_list_panel.set_visible_child_name("list" if rows else "empty")
        self.job_list_panel.set_vexpand(not rows)
        for detail in (self.detail_info, self.detail_tabs):
            detail.set_no_show_all(not rows)
            detail.set_visible(bool(rows))

    def tick(self, preferred: str | None = None) -> bool:
        listing = jobs.list_jobs(self.job_cache)
        signature = tuple(
            (j["id"], j["status"], j.get("stop_requested", False),
             jobs.is_map_approved(j["result_dir"])[0] if j.get("kind") == "map" and j["status"] == "done" and j.get("result_dir") else None)
            for j in listing
        )
        self.job_listing = {job["id"]: job for job in listing}
        refresh = self.signature != signature or preferred is not None
        if refresh:
            self.signature = signature
            self.rebuild_job_list(preferred)
            if not (self.submitting or self.closing):
                running = sum(j["status"] == "running" for j in listing)
                queued = sum(j["status"] == "queued" for j in listing)
                self.task_summary.set_text(f"{running} 執行中 · {queued} 排隊 · 共 {len(listing)} 筆"
                                           if listing else "尚無任務")
            self.refresh_map_choices()
            self.schedule_readiness()
        if self.selected:
            job = self.job_listing[self.selected]
            if refresh or job["status"] not in FINAL or not self.log_complete:
                self.update_detail(job)
        return True

    def _render_progress_view(self, job: dict, stage: int | None, headline: str, sub: str) -> None:
        self.progress_headline.set_text(headline)
        self.progress_sub.set_text(sub)
        for child in self.progress_steps_box.get_children():
            self.progress_steps_box.remove(child)
        kind = job["kind"]
        if kind == "map":
            original = job["engine"] == "original"
            steps = [
                (index, key) for index, (key, _) in enumerate(jobs.STAGES)
                if not original or (index != 5 and (index != 3 or job.get("request", {}).get("dense")))
            ]
            for num, (index, key) in enumerate(steps, start=1):
                title, desc = jobs.STAGE_GUIDE.get(key, (key, ""))
                if stage is not None and index < stage:
                    mark, cls = f"✓ {num}. {title}", "stage-row-done"
                elif stage is not None and index == stage:
                    mark, cls = f"▶ {num}. {title}（進行中）", "stage-row-active"
                else:
                    mark, cls = f"○ {num}. {title}", "stage-row-pending"
                row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
                row.pack_start(css_label(mark, cls, wrap=True), False, False, 0)
                if stage is not None and index == stage:
                    row.pack_start(css_label("    " + desc, "hint", wrap=True), False, False, 0)
                self.progress_steps_box.pack_start(row, False, False, 0)
        else:
            desc_map = {
                "cruise": "系統正在逐格比對巡航影片與 3D 地圖，計算無人機位置與朝向。",
                "export": "正在整理地圖、模型與定位設定檔並壓縮成場域 ZIP。",
                "pack": "正在打包建圖轉接包，完成後會出現在成果清單中。",
            }
            self.progress_steps_box.pack_start(css_label(desc_map.get(kind, "任務執行中…"), "notready", wrap=True), False, False, 0)
        self.progress_steps_box.show_all()
        self.result_stack.set_visible_child_name("progress")

    def update_stage(self, job: dict) -> None:
        """Distinguish job state, current phase, and human-friendly progress view."""
        status, kind = job["status"], job["kind"]
        self.stage_bar.set_visible(status == "running")
        if status != "running" or kind != "map":
            self.stage_label.hide()
        self.phase_label.set_visible(status in ("queued", "running") or (status != "done" and kind == "map"))
        if job.get("stop_requested") and status == "running":
            self.stage_label.hide()
            self.phase_label.set_text("正在安全結束處理程序…")
            self.stage_bar.pulse()
            self._render_progress_view(job, None, "正在安全停止任務…", "已完成階段會保留在硬碟中。")
            return
        if status == "queued":
            self.phase_label.set_text("排隊等候中（前一個任務完成後將自動開始）")
            self._render_progress_view(job, None, "排隊等候中", "為了避免顯示卡記憶體爆掉，系統一次只執行一筆任務，輪到後會自動啟動。")
            return
        if status == "done":
            self.phase_label.hide()
            return
        if status != "running" and kind != "map":
            return

        info = jobs.parse_progress(jobs.read_log_tail(job["id"]))
        stage = info["stage"]
        if kind == "map":
            current_key = jobs.STAGES[stage][0] if stage is not None else None
            current = jobs.STAGE_GUIDE[current_key][0] if current_key in jobs.STAGE_GUIDE else (
                jobs.STAGES[stage][1] if stage is not None else "準備環境"
            )
            self.stage_label.set_visible(status == "running" and stage is not None)
            if status != "running":
                self.phase_label.set_text(f"最後停在階段：{current}")
                return
            original = job["engine"] == "original"
            steps = [(index, name) for index, (_, name) in enumerate(jobs.STAGES)
                     if not original or (index != 5 and (index != 3 or job.get("request", {}).get("dense")))]
            if stage is not None:
                self.stage_label.set_text("  ·  ".join(
                    f"{'✓' if index < stage else '▶' if index == stage else '○'} {name}" for index, name in steps))
            title = f"{current}中"
        else:
            title = {"cruise": "巡航定位計算中", "pack": "打包成果中", "export": "匯出場域 ZIP 中"}[kind]

        fraction = None
        details = []
        phase = None
        if kind == "map" and stage == 2 and job["engine"] == "original":
            engine_text, engine_age = jobs.read_engine_log_tail(job)
            if engine_age is not None and time.time() - engine_age >= job["created"]:
                phase = jobs.parse_mapping_phase(engine_text)
                details.append(f"日誌 {format_duration(engine_age)} 前更新")
        if phase and phase["phase"]:
            title = phase["phase"]
            remaining, elapsed = phase.get("remaining_s"), phase.get("elapsed_s")
            if remaining is not None and remaining >= 1:
                scope = "重建 3D 點" if phase.get("done") else "此輪校正"
                details.insert(0, f"{scope}約剩 {format_duration(remaining)}")
            elif elapsed is not None:
                details.insert(0, f"此輪已運算 {format_duration(elapsed)}")
            done, total = phase.get("done"), phase.get("total")
            if done and total and done < total and remaining:
                fraction = done / total
        elif (kind == "cruise" or (kind == "map" and stage == 2)) and info["total"] and info["done"] < info["total"]:
            title += f"（{info['done']}/{info['total']}）"
            if info["remaining"] not in (None, "00:00"):
                details.insert(0, f"目前步驟約剩 {info['remaining']}")
            fraction = info["done"] / info["total"]
        elif kind == "map" and stage == 2 and info["estimate"]:
            details.insert(0, f"起始預估總時間約 {info['estimate']}")

        summary_line = " · ".join([title, *details])
        self.phase_label.set_text(summary_line)
        if fraction is None:
            self.stage_bar.pulse()
        else:
            self.stage_bar.set_fraction(fraction)
        sub = " · ".join(details) if details else "系統正在運算中，請耐心稍候。"
        self._render_progress_view(job, stage, title, sub)

    def update_detail(self, job: dict) -> None:
        title = f"{KIND_NAME.get(job['kind'], job['kind'])}：{job.get('name', '')}"
        self.title_label.set_text(title)
        self.title_label.set_tooltip_text(title)
        status = job["status"]
        first_final_view = status in FINAL and self.shown != (job["id"], status)
        stopping = status == "running" and job.get("stop_requested", False)
        now = time.time()
        start = job.get("created", now)
        end = job.get("finished") or now
        duration = f"{'總耗時' if status in FINAL else '已用時間'} {format_duration(end - start)}"
        engine = "原始版" if job["engine"] == "original" else "MoGe-3"
        extra = f"\n{GLib.markup_escape_text(job['error'])}" if job.get("error") else ""
        state = "停止中" if stopping else STATUS.get(status, status)
        color = STATUS_COLOR.get(status)
        state_markup = f'<span foreground="{color}">{GLib.markup_escape_text(state)}</span>' if color else GLib.markup_escape_text(state)
        self.status_label.set_markup(f"<b>{state_markup}</b> · {engine} · {duration}{extra}")

        path = job.get("result_dir") or ""
        self.path_label.set_text(f"儲存位置：{path}")
        self.path_label.set_tooltip_text(path or None)
        self.path_label.set_visible(bool(path))

        if status not in FINAL or first_final_view:
            self.update_stage(job)

        self.stop_button.set_label("取消排隊" if status == "queued" else "停止任務")
        self.stop_button.set_visible(status in ("queued", "running"))
        self.stop_button.set_sensitive(status in ("queued", "running") and not stopping)

        resumable = status in ("failed", "stopped", "interrupted")
        self.resume_button.set_visible(resumable)
        self.resume_button.set_sensitive(resumable and not self.submitting)
        if resumable and job["kind"] == "map" and job["engine"] == "original":
            if first_final_view:
                preview = "；".join(f"{s}：{a}" for s, a in jobs.resume_plan_friendly(job))
                self.resume_button.set_tooltip_text(f"沿用原設定從上次進度續跑。\n{preview}")
        else:
            self.resume_button.set_tooltip_text("用原本的設定重新執行")

        self.delete_button.set_sensitive(status in FINAL)
        self.delete_button.set_visible(status in FINAL)
        self.open_button.set_sensitive(bool(path) and (Path(path).exists() or Path(path).parent.is_dir()))
        self.update_log(job)
        if first_final_view:
            self.shown = (job["id"], status)
            self.show_result(job)
            # Always keep non-engineers on the human-friendly "進度與成果" tab!
            self.show_detail_tab(self.results_page)

    def update_log(self, job: dict) -> None:
        if self.log_complete:
            return
        final = job["status"] in FINAL
        old_offset = self.log_offset
        chunk, self.log_offset = jobs.read_log(job["id"], old_offset, final=final)
        self.open_log_button.set_sensitive(self.log_offset is not None)
        self.log_complete = final and not chunk and self.log_offset == old_offset
        buffer = self.log.get_buffer()
        if old_offset is not None and self.log_offset is not None and self.log_offset < old_offset:
            buffer.set_text("")
        if chunk:
            buffer.insert(buffer.get_end_iter(), chunk.replace("\r\n", "\n").replace("\r", "\n"))
            if buffer.get_line_count() > 4000:
                buffer.delete(buffer.get_start_iter(), buffer.get_iter_at_line(buffer.get_line_count() - 3000))
            if buffer.get_char_count() > 300_000:
                buffer.delete(buffer.get_start_iter(), buffer.get_iter_at_offset(buffer.get_char_count() - 250_000))
            if self.autoscroll and self.log_page.get_mapped():
                GLib.idle_add(self.scroll_log_to_end)

    def update_viewer_label(self) -> None:
        text = self.viewer.describe()
        if getattr(self, "viewer_source", ""):
            text = f"【{self.viewer_source}】" + text
        self.viewer_label.set_text(text)

    def load_map_viewer(self, job: dict) -> None:
        self.approved_dir = job.get("result_dir") if job["status"] == "done" else None
        self.approved_engine = job["engine"] if self.approved_dir else ""
        self.clear_cloud()
        if self.approved_dir and (ply := jobs.map_pointcloud(job)) is not None:
            self.request_cloud("定位用地圖", ply)
        self.refresh_approval_ui()

    def refresh_approval_ui(self) -> None:
        self.approval_label.set_visible(bool(self.approved_dir))
        if not self.approved_dir:
            self.approve_button.hide()
            self.use_map_button.hide()
            self.export_button.hide()
            self.connect_warn.hide()
            return
        approved, info = jobs.is_map_approved(self.approved_dir)
        if approved:
            when = time.strftime("%m-%d %H:%M", time.localtime(info.get("approved_at", 0)))
            self.approval_label.set_markup(
                f'<span foreground="#1a7f37" weight="bold">✓ 已確認可用（{GLib.markup_escape_text(when)}）</span>'
                "　現在可以直接用來做巡航定位，或匯出給其他電腦。"
            )
        else:
            self.approval_label.set_text(
                "尚未確認：請先旋轉、放大下方 3D 地圖（可按「俯視」「全螢幕大視窗」），確認完整無明顯錯位後按「✓ 確認地圖可用」。"
            )
        self.approve_button.set_visible(not approved)
        self.approve_button.set_sensitive(bool(self.viewer_info))
        self.use_map_button.set_visible(approved)
        self.use_map_button.set_sensitive(self.engines.get(self.approved_engine, {}).get("ready", False))
        self.export_button.set_visible(approved and self.approved_engine == "original")
        exported = jobs.delivery_archive(self.approved_dir).is_file()
        self.export_button.set_label("重新匯出場域 ZIP" if exported else "匯出場域 ZIP")
        conn = jobs.map_connectivity(self.approved_dir)
        if conn is not None and not conn["connected"] and len(conn["components"]) > 1:
            names = "、".join(sorted({v["source"] for v in conn["videos"].values()}))
            self.connect_warn.set_text(
                f"⚠ 警示：這份地圖分成 {len(conn['components'])} 個沒有接通的區塊（{names}）。"
                "跨影片共視不足，請勿直接當成已連通的單張巡航地圖使用。"
            )
            self.connect_warn.show()
        else:
            self.connect_warn.hide()

    def approve_current_map(self, _button=None) -> None:
        if not self.approved_dir or not self.viewer_info:
            return
        # Safety guard before confirming a disconnected or auto-calibrated map
        warnings = []
        conn = jobs.map_connectivity(self.approved_dir)
        if conn is not None and not conn["connected"] and len(conn["components"]) > 1:
            warnings.append(f"• 這張地圖分成 {len(conn['components'])} 個不相連區塊，跨區巡航可能會定位中斷。")
        if self.selected and self.selected in self.job_listing and jobs.uses_approximate_calibration(self.job_listing[self.selected]):
            warnings.append("• 這張地圖使用自動估算相機，正式使用前請務必用獨立實測影片驗證定位準確度。")
        if warnings:
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.YES_NO,
                text="這張地圖有注意事項，確定仍要標記為「可用」嗎？",
            )
            dialog.format_secondary_text("\n".join(warnings))
            answer = dialog.run()
            dialog.destroy()
            if answer != Gtk.ResponseType.YES:
                return
        try:
            info = dict(self.viewer_info)
            info["cloud"] = getattr(self, "viewer_source", "")
            jobs.approve_map(self.approved_dir, info)
        except OSError as error:
            self.error(f"寫入確認紀錄失敗：{error}")
            return
        self.refresh_approval_ui()
        self.refresh_map_choices()
        self.signature = None
        self.tick()
        self.schedule_readiness()

    def use_current_map(self, _button=None) -> None:
        path, engine = self.approved_dir, self.approved_engine
        if not path or not self.engines.get(engine, {}).get("ready", False):
            return
        if engine != self.engine and engine in self.radios:
            self.radios[engine].set_active(True)
        self.map_dir.set_text(path)
        self.set_compact_page(False)
        self.workflow.set_current_page(1)
        self.query.grab_focus()

    def export_current_map(self, _button=None) -> None:
        if not self.approved_dir or self.approved_engine != "original":
            return
        base = Path(self.approved_dir)
        archive = jobs.delivery_archive(base)
        dense = "\n• 精細稠密點雲（map/map_dense.ply）" if (base / "run/products/map/dense/dense.ply").is_file() else ""
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.YES_NO, text="要產生給另一台電腦使用的場域 ZIP 嗎？",
        )
        dialog.format_secondary_text(
            f"輸出檔案：{archive.name}{'（會取代先前匯出的檔案）' if archive.is_file() else ''}\n\n"
            f"內含項目：\n• 場域設定與 3D 主地圖{dense}\n• 巡航定位模型與關鍵影格資料\n\n"
            "定位需要的資料都在這一個 ZIP 裡，不會包含原始影片。把它複製到定位電腦匯入即可，不必解壓縮。"
        )
        # A map filmed by another camera is still localized with the ANAFI stream unless told otherwise.
        choice, same_camera = jobs.export_camera_choice(base), None
        if choice == "anafi":
            dialog.get_message_area().pack_start(css_label(
                "定位電腦請使用 Parrot ANAFI 的畫面；要用拍攝這張地圖的相機定位，請改用本程式的「② 巡航定位」。",
                "hint", wrap=True), False, False, 0)
            dialog.get_message_area().show_all()
        elif choice == "ask":
            box = dialog.get_message_area()
            anafi = Gtk.RadioButton.new_with_label_from_widget(None, "定位時使用 Parrot ANAFI（真機飛行選這個）")
            same_camera = Gtk.RadioButton.new_with_label_from_widget(anafi, "定位時使用拍攝這張地圖的同一台相機")
            box.pack_start(anafi, False, False, 0)
            box.pack_start(same_camera, False, False, 0)
            box.show_all()
        answer = dialog.run()
        query = "" if choice == "map" or (same_camera and same_camera.get_active()) else str(jobs.BUILTIN_CAMERA_PROFILE)
        dialog.destroy()
        if answer == Gtk.ResponseType.YES:
            self.submit({"kind": "export", "engine": "original", "map": str(base), "query_intrinsics": query})

    def _show_diagnosis_card(self, job: dict) -> None:
        diag = jobs.diagnose_failure(job)
        ctx = self.diag_card.get_style_context()
        for c in ("banner-bad", "banner-warn", "banner-info"):
            ctx.remove_class(c)
        ctx.add_class("banner-warn" if job["status"] in ("stopped", "interrupted") else "banner-bad")
        self.diag_title.set_text(diag["title"])
        self.diag_summary.set_text(diag["summary"])
        self.diag_steps.set_text("建議怎麼做：\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(diag["steps"], 1)))
        if job["kind"] == "map" and job["engine"] == "original" and diag["can_resume"]:
            preview = " · ".join(f"{s}：{a}" for s, a in jobs.resume_plan_friendly(job))
            self.diag_resume_preview.set_text("若按「續跑」，進度沿用預估：" + preview)
            self.diag_resume_preview.show()
        else:
            self.diag_resume_preview.hide()
        if diag.get("snippet"):
            self.diag_snippet.set_text(f"系統最後訊息：{diag['snippet']}")
            self.diag_snippet.show()
        else:
            self.diag_snippet.hide()
        self.diag_resume_btn.set_visible(diag["can_resume"])
        self.diag_resume_btn.set_sensitive(not self.submitting)
        self.diag_check_btn.set_visible(diag["suggest_diagnostics"])
        self.diag_copy_btn.set_visible(job["status"] == "failed")
        self.result_stack.set_visible_child_name("diagnosis")

    def show_result(self, job: dict | None) -> None:
        self.plot_points = []
        self.transfer_box.hide()
        self.health_card.hide()
        self.cloud_error.hide()
        self.connect_warn.hide()
        self.calibration_warn.set_visible(
            bool(job and job["kind"] == "map" and job["engine"] == "moge3" and jobs.uses_approximate_calibration(job))
        )
        if job is None or job["kind"] != "map":
            self.approved_dir = None
            self.approved_engine = ""
            self.clear_cloud()
        if job is None:
            self.result_hint.set_text("成果會在任務結束後顯示。")
            self.result_stack.set_visible_child_name("hint")
            return
        if job["status"] in ("failed", "stopped", "interrupted"):
            # Show friendly diagnosis card right away; if map has partial outputs, keep opening via folder button.
            self._show_diagnosis_card(job)
            return
        if job["kind"] == "map":
            rows = jobs.map_result(job)
            self.file_store.clear()
            for row in rows:
                self.file_store.append([row["label"], row["path"], row["size"]])
            health = jobs.map_quality_summary(job)
            if health:
                hctx = self.health_card.get_style_context()
                for c in ("banner-good", "banner-warn", "banner-bad"):
                    hctx.remove_class(c)
                hctx.add_class({"good": "banner-good", "warn": "banner-warn", "bad": "banner-bad"}[health["level"]])
                self.health_headline.set_text(health["headline"])
                self.health_detail.set_text(health["detail"])
                self.health_card.show()
            if rows:
                self.result_stack.set_visible_child_name("files")
            else:
                self.result_hint.set_text("尚無產出檔案")
                self.result_stack.set_visible_child_name("hint")
            self.load_map_viewer(job)
            return
        if job["kind"] == "export":
            rows = jobs.export_result(job)
            self.file_store.clear()
            for row in rows:
                self.file_store.append([row["label"], row["path"], row["size"]])
            if rows:
                path = Path(rows[0]["path"])
                self.transfer_hint.set_text(
                    f"✓ 要交給定位電腦的檔案：{path.name}（只需要這一個）\n"
                    "① 按「開啟輸出資料夾」找到它，用隨身碟或雲端硬碟複製到定位電腦，不必解壓縮。\n"
                    "② 在定位電腦執行 bash 一鍵啟動.sh，按「匯入地圖 ZIP…」或「＋ 新增地圖」選它。"
                )
                self.transfer_box.show()
                self.result_stack.set_visible_child_name("files")
            else:
                self.result_hint.set_text("找不到已匯出的場域交付檔案，可能已被搬移或刪除。")
                self.result_stack.set_visible_child_name("hint")
            return
        if job["kind"] == "pack":
            rows = jobs.pack_result(job)
            self.file_store.clear()
            for row in rows:
                self.file_store.append([row["label"], row["path"], row["size"]])
            if rows:
                self.result_stack.set_visible_child_name("files")
            else:
                self.result_hint.set_text("找不到轉接包檔案，可能已被搬移。")
                self.result_stack.set_visible_child_name("hint")
            return

        # Cruise result
        try:
            data = jobs.cruise_result(job)
        except (OSError, ValueError) as error:
            self.result_hint.set_text(f"無法讀取巡航成果：{error}")
            self.result_stack.set_visible_child_name("hint")
            return
        if data is None:
            self.result_hint.set_text("尚無巡航定位結果。")
            self.result_stack.set_visible_child_name("hint")
            return

        coverage = data["coverage"]
        frames = data["frames"]
        cctx = self.cruise_card.get_style_context()
        for c in ("banner-good", "banner-warn", "banner-bad", "banner-info"):
            cctx.remove_class(c)
        if coverage is None:
            cctx.add_class("banner-info")
            self.cruise_verdict.set_text("巡航定位已完成")
        elif coverage >= 0.85:
            cctx.add_class("banner-good")
            self.cruise_verdict.set_text(f"✓ 定位狀況良好（覆蓋率 {coverage * 100:.1f}%）")
        elif coverage >= 0.50:
            cctx.add_class("banner-warn")
            self.cruise_verdict.set_text(f"⚠ 部分區段定位中斷（覆蓋率 {coverage * 100:.1f}%）")
        else:
            cctx.add_class("banner-bad")
            self.cruise_verdict.set_text(f"✕ 定位覆蓋率偏低（{coverage * 100:.1f}%）— 請確認相機與飛行範圍是否與地圖一致")

        counts = " · ".join(f"{POSE_NAME.get(k, k)} {v}" for k, v in data["status_counts"].items())
        summary = f"共分析 {frames:,} 影格" if frames is not None else "巡航航跡摘要"
        self.cruise_summary.set_text(f"{summary}　（{counts}）" if counts else summary)
        self.coverage_bar.set_visible(coverage is not None)
        if coverage is not None:
            self.coverage_bar.set_fraction(max(0.0, min(1.0, coverage)))
            self.coverage_bar.set_text(f"定位覆蓋率 {coverage * 100:.1f}%")
        legend_dots = "　".join(
            f'<span foreground="#{r:02x}{g:02x}{b:02x}">●</span> {POSE_NAME[k]}'
            for k, (r, g, b) in POSE_COLOR.items()
        )
        self.legend.set_markup(
            '<span foreground="#22d366">●</span> 起點　<span foreground="#f85149">■</span> 終點　'
            + legend_dots
            + "\n航跡俯視圖（地圖比例座標，無定位區間不會硬連線）。"
        )
        self.plot_points = data["points"]
        self.plot_holder.set_visible(bool(self.plot_points))
        self.plot_empty.set_visible(not self.plot_points)
        self.legend.set_visible(bool(self.plot_points))
        self.plot_width = 0
        self.result_stack.set_visible_child_name("cruise")
        self.redraw_plot()

    def redraw_plot(self) -> None:
        width = max(self.plot_holder.get_allocated_width() - 8, 320)
        if not self.plot_points:
            self.plot_image.clear()
            return
        if width == self.plot_width:
            return
        self.plot_width = width
        self.plot_image.set_from_pixbuf(render_trajectory(self.plot_points, width, 232))


def main() -> None:
    if not jobs.acquire_gui_lock():
        dialog = Gtk.MessageDialog(
            modal=True, message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.OK,
            text="程式已經開啟中，請在下方工作列或桌面上找原本的視窗。",
        )
        dialog.run()
        dialog.destroy()
        return
    window = App()
    window.show_all()
    Gtk.main()


if __name__ == "__main__":
    main()
