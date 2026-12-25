#!/usr/bin/env python3
"""Choose a validated site map/profile and replay video before opening the UI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import NoReturn


class SelectionError(RuntimeError):
    """A map/profile or video could not be selected safely."""


MODE_LOCALIZE = "localize"
MODE_EXPAND = "expand"
MODES = (MODE_LOCALIZE, MODE_EXPAND)
MODE_LABELS = {
    MODE_LOCALIZE: "純定位（主程式原版）",
    MODE_EXPAND: "定位＋擴圖（實驗版）",
}
MODE_NOTES = {
    MODE_LOCALIZE: "只用既有地圖定位，不新增地圖點。",
    MODE_EXPAND: (
        "離開舊圖範圍時建立暫時點與子圖，回到舊圖後縫合；"
        "實驗演算法，離線驗證尚未全面勝過純定位。"
    ),
}
#: Expansion site packages are the workmap-enabled releases under 地圖檔/場域/<site>/releases.
EXPANSION_SITES_DIR = "地圖檔/場域"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv"}


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def python_executable() -> Path:
    value = Path(os.environ.get("SFM_UI_PYTHON", sys.executable)).expanduser()
    return Path(os.path.abspath(value))


def load_profile(profile_path: Path):
    control_dir = (
        profile_path.parents[1]
        if profile_path.parent.name == "site_profiles"
        else workspace_root() / "控制介面程式"
    )
    if str(control_dir) not in sys.path:
        sys.path.insert(0, str(control_dir))
    from site_profile import load_site_profile

    try:
        return load_site_profile(profile_path)
    except ValueError as exc:
        raise SelectionError(str(exc)) from exc


def discover_profiles(root: Path) -> list[tuple[Path, object]]:
    profiles: list[tuple[Path, object]] = []
    profile_dir = root / "控制介面程式/site_profiles"
    paths = [
        *profile_dir.glob("*.json"),
        *(root / "地圖檔/場域").glob("*/site_profile.json"),
    ]
    for path in sorted(paths):
        try:
            profile = load_profile(path)
        except SelectionError:
            continue
        profiles.append((path.resolve(), profile))
    return profiles


def profile_for_map(root: Path, map_path: Path) -> tuple[Path, object]:
    selected = map_path.expanduser().resolve()
    if selected.suffix.lower() == ".json":
        profile = load_profile(selected)
        return selected, profile
    if selected.suffix.lower() != ".ply":
        raise SelectionError("請選擇地圖 PLY 或 site profile JSON。")
    matches = [
        (path, profile)
        for path, profile in discover_profiles(root)
        if profile.map_ply.resolve() == selected
    ]
    if not matches:
        raise SelectionError(
            "找不到與此 PLY 配對的有效 site profile。"
            " PLY 不能單獨定位，請把完整場域包與 profile 放入工作區。"
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path, _profile in matches)
        raise SelectionError(
            f"一個 PLY 對應多個 profile，請直接選 profile JSON: {names}"
        )
    return matches[0]


def profile_mode(profile) -> str:
    """Expansion iff the profile's SHA-bound direct runtime profile enables the workmap."""
    path = profile.localizer_profile
    if path is None:
        return MODE_LOCALIZE
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SelectionError(f"無法讀取定位 profile {path}: {exc}") from exc
    section = raw.get("online_workmap") if isinstance(raw, dict) else None
    enabled = isinstance(section, dict) and section.get("enabled") is True
    return MODE_EXPAND if enabled else MODE_LOCALIZE


def discover_expansion_profiles(root: Path) -> list[tuple[Path, object]]:
    base = root / EXPANSION_SITES_DIR
    paths = [
        *base.glob("*/site_profile.json"),
        *base.glob("*/releases/*/site_profile.json"),
    ]
    found: list[tuple[Path, object]] = []
    for path in sorted(paths):
        try:
            profile = load_profile(path)
            if profile_mode(profile) == MODE_EXPAND:
                found.append((path.resolve(), profile))
        except SelectionError:
            continue
    return found


def expansion_profile_for(root: Path, profile) -> tuple[Path, object]:
    """The expansion site package built on the same map PLY (same SHA-256)."""
    map_sha = profile.asset_sha256.map_ply
    matches = [
        (path, candidate)
        for path, candidate in discover_expansion_profiles(root)
        if map_sha is not None and candidate.asset_sha256.map_ply == map_sha
    ]
    if not matches:
        raise SelectionError(
            f"這張地圖沒有對應的定位＋擴圖場域包（需放在 {EXPANSION_SITES_DIR} 且地圖 PLY 相同）。"
        )
    if len(matches) > 1:
        names = ", ".join(str(path) for path, _candidate in matches)
        raise SelectionError(f"這張地圖對應多個定位＋擴圖場域包，請直接選 profile JSON: {names}")
    return matches[0]


def choose_mode(*, expand_blocked: str | None) -> str:
    """Ask which localization to run; the expansion choice is disabled when blocked."""
    result: dict[str, str | None] = {"mode": None}
    try:
        import tkinter as tk

        operator_dir = str(workspace_root() / "控制介面程式" / "operator_interface")
        if operator_dir not in sys.path:
            sys.path.insert(0, operator_dir)
        from operator_fonts import FONT_TITLE, configure_tk_ui_fonts

        app = tk.Tk()
        configure_tk_ui_fonts(app)
        app.title("選擇定位模式")
        app.attributes("-topmost", True)
        app.resizable(False, False)
        variable = tk.StringVar(value=MODE_LOCALIZE)
        tk.Label(app, text="這次要使用哪一種定位？", font=FONT_TITLE).pack(
            anchor="w", padx=14, pady=(12, 6)
        )
        for mode in MODES:
            tk.Radiobutton(
                app,
                text=MODE_LABELS[mode],
                variable=variable,
                value=mode,
                anchor="w",
                state="disabled" if mode == MODE_EXPAND and expand_blocked else "normal",
            ).pack(anchor="w", padx=14)
            tk.Label(
                app, text=MODE_NOTES[mode], wraplength=380, justify="left", fg="gray30"
            ).pack(anchor="w", padx=36, pady=(0, 6))
        if expand_blocked:
            tk.Label(
                app, text=expand_blocked, wraplength=380, justify="left", fg="red"
            ).pack(anchor="w", padx=14, pady=(0, 6))

        def confirm() -> None:
            result["mode"] = variable.get()
            app.destroy()

        row = tk.Frame(app)
        row.pack(fill="x", padx=14, pady=10)
        tk.Button(row, text="開始", command=confirm).pack(side="left")
        tk.Button(row, text="取消", command=app.destroy).pack(side="right")
        app.protocol("WM_DELETE_WINDOW", app.destroy)
        app.mainloop()
    except Exception as exc:
        raise SelectionError(f"無法開啟模式選擇視窗，請確認 tkinter/X11: {exc}") from exc
    if result["mode"] is None:
        raise SelectionError("已取消選擇。")
    return str(result["mode"])


def resolve_mode_profile(
    root: Path, profile_path: Path, profile, mode: str | None, *, explicit: bool
) -> tuple[Path, object]:
    """Return the site profile that runs the chosen localization mode.

    An explicitly named profile is never swapped: it fixes the mode, and a
    conflicting --mode is refused rather than silently ignored.
    """
    if mode is not None and mode not in MODES:
        raise SelectionError(f"未知的定位模式: {mode}")
    current = profile_mode(profile)
    if explicit or current == MODE_EXPAND:
        if mode is not None and mode != current:
            raise SelectionError(
                f"指定的 site profile 是「{MODE_LABELS[current]}」，與 --mode {mode} 衝突；"
                "要換模式請改選地圖 PLY。"
            )
        return profile_path, profile
    blocked = None
    expansion = None
    try:
        expansion = expansion_profile_for(root, profile)
    except SelectionError as exc:
        blocked = str(exc)
    if mode is None:
        mode = choose_mode(expand_blocked=blocked)
    if mode == MODE_EXPAND:
        if expansion is None:
            raise SelectionError(blocked or "沒有對應的定位＋擴圖場域包")
        return expansion
    return profile_path, profile


def choose_file(
    root, *, title: str, initialdir: Path, filetypes: list[tuple[str, str]]
) -> Path:
    try:
        import tkinter as tk
        from tkinter import filedialog

        app = tk.Tk()
        app.withdraw()
        app.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title=title,
            initialdir=str(initialdir if initialdir.is_dir() else root),
            filetypes=filetypes,
        )
        app.destroy()
    except Exception as exc:
        raise SelectionError(f"無法開啟檔案選擇器，請確認 tkinter/X11: {exc}") from exc
    if not selected:
        raise SelectionError("已取消選擇。")
    return Path(selected).expanduser().resolve()


def import_site_zip(root: Path, archive: Path) -> Path:
    """Import a 建圖端 site ZIP and return the installed profile."""
    for folder in (root / "控制介面程式", root / "控制介面程式/operator_interface"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from local_site_assets import LocalSitePackageProvider, extract_site_zip

    extracted = None
    step = "第 1 步「解開 ZIP」"
    advice = "請重新複製這個 ZIP（不要自己解壓縮），並確認硬碟有足夠空間。"
    try:
        extracted = extract_site_zip(archive)
        step = "第 2 步「檢查地圖並建立檢索資料」"
        advice = "請在建圖電腦重新匯出；仍失敗時把這段訊息拍照傳給維護者。"
        return LocalSitePackageProvider(root / EXPANSION_SITES_DIR).import_folder(extracted).profile_path
    except Exception as exc:  # the GPU step raises RuntimeError; every failure names its step
        raise SelectionError(f"匯入 {archive.name} 失敗，停在{step}：{exc}\n{advice}") from exc
    finally:
        if extracted is not None:
            shutil.rmtree(extracted, ignore_errors=True)


def _import_in_background(app, root: Path, status, buttons: list, finish) -> None:
    """Ask for a ZIP and import it off the Tk thread; ``finish`` gets the installed profile."""
    from tkinter import filedialog

    from local_site_assets import download_folders

    selected = filedialog.askopenfilename(
        parent=app, title="選擇建圖電腦匯出的 ZIP（檔名開頭是「定位地圖_」）",
        initialdir=str(next(iter(download_folders()), Path.home())),
        filetypes=[("地圖 ZIP", "*.zip")],
    )
    if not selected:
        return
    for button in buttons:
        button.configure(state="disabled")
    status.set("匯入中，請稍候（大地圖可能需要數分鐘，請勿關閉視窗）…")
    outcome: list[Path | Exception] = []

    def work() -> None:
        try:
            outcome.append(import_site_zip(root, Path(selected)))
        except Exception as exc:
            outcome.append(exc)

    def poll() -> None:
        if not outcome:
            app.after(200, poll)
        elif isinstance(outcome[0], Path):
            finish(outcome[0])
        else:
            print(f"[選擇介面] ERROR: {outcome[0]}", file=sys.stderr, flush=True)
            status.set(str(outcome[0]))
            for button in buttons:
                button.configure(state="normal")

    threading.Thread(target=work, name="site-zip-import", daemon=True).start()
    poll()


def _site_window(app, root: Path, profiles: list[tuple[Path, object]], finish) -> None:
    import tkinter as tk

    operator_dir = str(root / "控制介面程式" / "operator_interface")
    if operator_dir not in sys.path:
        sys.path.insert(0, operator_dir)
    from operator_fonts import FONT_TITLE, configure_tk_ui_fonts

    configure_tk_ui_fonts(app)
    app.title("選擇地圖")
    tk.Label(app, text="這次要用哪一張地圖？", font=FONT_TITLE).pack(anchor="w", padx=14, pady=(12, 6))
    listing = tk.Listbox(app, width=72, height=min(12, max(4, len(profiles))), exportselection=False)
    for path, profile in profiles:
        listing.insert("end", f"{profile.display_name}（{path.parent.name}）")
    listing.selection_set(0)
    listing.pack(fill="both", expand=True, padx=14)
    status = tk.StringVar(value=(
        "要用自己的地圖：按「匯入地圖 ZIP…」，選建圖電腦產生的「定位地圖_…zip」。匯入過的地圖下次直接出現在清單裡。"
        if profiles else "這台電腦還沒有地圖，請按「匯入地圖 ZIP…」，選建圖電腦產生的「定位地圖_…zip」。"
    ))
    tk.Label(app, textvariable=status, wraplength=560, justify="left").pack(anchor="w", padx=14, pady=6)

    def confirm(_event=None) -> None:
        if listing.curselection():
            finish(profiles[listing.curselection()[0]][0])

    row = tk.Frame(app)
    row.pack(fill="x", padx=14, pady=10)
    buttons: list = []
    for text, command in (
        ("使用這張地圖", confirm),
        ("匯入地圖 ZIP…", lambda: _import_in_background(app, root, status, buttons, finish)),
        ("取消", app.destroy),
    ):
        buttons.append(tk.Button(row, text=text, command=command))
        buttons[-1].pack(side="left", padx=(0, 8))
    listing.bind("<Double-Button-1>", confirm)


def choose_site(root: Path, profiles: list[tuple[Path, object]]) -> Path:
    """List the installed maps; a new one can be imported from its ZIP."""
    chosen: list[Path] = []
    try:
        import tkinter as tk

        app = tk.Tk()

        def finish(path: Path) -> None:
            chosen.append(path)
            app.destroy()

        _site_window(app, root, profiles, finish)
        app.mainloop()
    except Exception as exc:
        raise SelectionError(f"無法開啟地圖選擇視窗，請確認 tkinter/X11: {exc}") from exc
    if not chosen:
        raise SelectionError("已取消選擇。")
    return chosen[0]


def matching_video(root: Path, profile) -> Path | None:
    """The test video named after this map, so another site's clip is never replayed on it."""
    videos = [
        path
        for path in (root / "模擬器/測試影片").glob("*")
        if path.suffix.lower() in VIDEO_SUFFIXES and profile.site_id.startswith(path.stem)
    ]
    return videos[0] if len(videos) == 1 else None


def video_folder(root: Path) -> Path:
    """Where the file chooser opens: a recording of the user's own site is usually a download."""
    operator_dir = str(root / "控制介面程式" / "operator_interface")
    if operator_dir not in sys.path:
        sys.path.insert(0, operator_dir)
    from local_site_assets import download_folders

    return next(iter(download_folders()), root / "模擬器/測試影片")


def select_inputs(
    root: Path,
    *,
    map_path: Path | None = None,
    profile_path: Path | None = None,
    video_path: Path | None = None,
    mode: str | None = None,
) -> tuple[Path, Path, Path]:
    explicit = profile_path is not None or (
        map_path is not None and map_path.suffix.lower() == ".json"
    )
    if profile_path is None and map_path is None:
        # Always listed, even with only the demo map: importing a ZIP starts here.
        profile_path = choose_site(root, discover_profiles(root))
        chosen = load_profile(profile_path)
        video_path = video_path or matching_video(root, chosen)
        map_sha = chosen.asset_sha256.map_ply
        if not any(
            candidate.asset_sha256.map_ply == map_sha
            for _path, candidate in discover_expansion_profiles(root)
        ):
            mode = mode or MODE_LOCALIZE  # nothing to choose between
    selected_profile, profile = (
        (profile_path.expanduser().resolve(), load_profile(profile_path))
        if profile_path is not None
        else profile_for_map(root, map_path)
    )
    selected_profile, profile = resolve_mode_profile(
        root, selected_profile, profile, mode, explicit=explicit
    )
    if video_path is None:
        video_path = choose_file(
            root,
            title=f"選擇要定位的影片（必須和地圖 {profile.site_id} 是同一個場域）",
            initialdir=video_folder(root),
            filetypes=[
                ("模擬影片", "*.mp4 *.MP4 *.mov *.MOV *.mkv *.MKV"),
                ("所有檔案", "*"),
            ],
        )
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise SelectionError(f"影片不存在或為空檔案: {video_path}")
    return selected_profile, profile.map_ply.resolve(), video_path


def launch(root: Path, profile_path: Path, video_path: Path, *, dry_run: bool) -> NoReturn:
    launcher = root / "控制介面程式/影片模擬串流/啟動.sh"
    python_bin = python_executable()
    env = os.environ.copy()
    env.update(
        {
            "SFM_WORKSPACE_ROOT": str(root.resolve()),
            "SFM_TORCH_HUB_CACHE": str(root / "執行環境/torch_hub_cache"),
            "SFM_UI_PYTHON": str(python_bin),
            "SFM_LOCALIZER_PYTHON": str(python_bin),
            "SFM_SITE_PROFILE": str(profile_path.resolve()),
            "VIDEO": str(video_path.resolve()),
        }
    )
    if dry_run:
        env["SFM_LAUNCH_DRY_RUN"] = "1"
    # Become the launcher instead of waiting for it: the window can be switched to a real
    # aircraft, and on Ctrl-C a waiting Python parent kills its child 0.25 s into the landing.
    sys.stdout.flush()
    os.chdir(root)
    os.execve(launcher, [str(launcher)], env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", dest="map_path", type=Path)
    parser.add_argument("--site-profile", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--mode",
        choices=MODES,
        help="localize=純定位, expand=定位＋擴圖；省略時用視窗選擇（明確指定 profile 時由 profile 決定）",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = workspace_root()
    try:
        profile_path, selected_map, video_path = select_inputs(
            root,
            map_path=args.map_path,
            profile_path=args.site_profile,
            video_path=args.video,
            mode=args.mode,
        )
        print(f"[選擇介面] mode={MODE_LABELS[profile_mode(load_profile(profile_path))]}")
        print(f"[選擇介面] site_profile={profile_path}")
        print(f"[選擇介面] map={selected_map}")
        print(f"[選擇介面] video={video_path}")
        launch(root, profile_path, video_path, dry_run=args.dry_run)
    except SelectionError as exc:
        print(f"[選擇介面] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
