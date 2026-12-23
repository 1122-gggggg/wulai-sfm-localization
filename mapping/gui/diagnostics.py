"""Desktop preflight. Runs independently of the GTK application and its engine environments."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = Path(__file__).resolve().parent


def _read_mem_gib() -> tuple[float, float] | None:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                info[parts[0][:-1]] = int(parts[1]) * 1024
        total = info.get("MemTotal")
        avail = info.get("MemAvailable") or info.get("MemFree")
        if total and avail is not None:
            return total / (2 ** 30), avail / (2 ** 30)
    except (OSError, ValueError):
        pass
    return None


def diagnose_items() -> dict:
    """Return structured environment checks for both CLI text and visual GUI checklists."""
    items: list[dict] = []
    missing_details: list[tuple[str, list[str]]] = []
    passed = True

    def add(label: str, status: str, detail: str, fix: str = "") -> None:
        nonlocal passed
        if status == "fail":
            passed = False
        items.append({"label": label, "status": status, "detail": detail, "fix": fix})

    host = os.environ.get("WSL_DISTRO_NAME")
    env_text = f"Windows / WSL2 · {host}" if host else platform.system()
    meta = [
        ("執行環境", f"{env_text} · {platform.release()}"),
        ("程式位置", str(ROOT)),
    ]

    add(
        "Python 版本",
        "ok" if sys.version_info >= (3, 10) else "fail",
        f"{platform.python_version()} · {sys.executable}（需要 3.10 以上）",
        "" if sys.version_info >= (3, 10) else "請安裝 Python 3.10 以上版本，或設定 ACAM_GUI_PYTHON。",
    )

    try:
        import gi
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk
        display, _ = Gtk.init_check(None)
        add(
            "桌面顯示",
            "ok" if display else "fail",
            "GTK 3 可正常開啟視窗" if display else "無法連接圖形桌面",
            "" if display else "請從圖形桌面開啟；Windows 請確認 WSLg 已啟用，或在 PowerShell 執行 wsl --update。",
        )
    except (ImportError, ValueError, OSError) as error:
        add(
            "桌面元件",
            "fail",
            f"缺少 GTK 3 元件（{error}）",
            "Ubuntu 請執行：sudo apt install python3-gi gir1.2-gtk-3.0",
        )

    try:
        import numpy
        add("3D 點雲顯示元件", "ok", f"NumPy {numpy.__version__}")
    except (ImportError, OSError) as error:
        add("3D 點雲顯示元件", "fail", f"缺少 NumPy（{error}）", "Ubuntu 請執行：sudo apt install python3-numpy")

    if host and str(ROOT).startswith("/mnt/"):
        add(
            "程式存放位置（WSL2）",
            "warn",
            f"目前位於 Windows 磁碟（{ROOT}），存取速度較慢且可能影響引擎環境",
            "建議請工程人員將程式安裝在 Ubuntu 家目錄內（例如 ~/a_click_a_map）。",
        )

    state = ROOT / "acam_gui"
    try:
        state.mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=state):
            free = shutil.disk_usage(state).free / 2**30
        if free < 20.0:
            add(
                "磁碟寫入與剩餘空間",
                "warn",
                f"可寫入，但剩餘空間偏低（{free:.1f} GiB，建議 20 GiB 以上）",
                "建圖過程需要較大空間，建議先清理磁碟或將輸出改到空間充足的硬碟。",
            )
        else:
            add("磁碟寫入與剩餘空間", "ok", f"可寫入，所在磁碟剩餘 {free:.1f} GiB")
    except OSError as error:
        add(
            "磁碟寫入與剩餘空間",
            "fail",
            f"無法寫入任務資料夾（{error}）",
            "請確認程式資料夾具有寫入權限，且磁碟未滿。",
        )

    mem = _read_mem_gib()
    if mem is not None:
        total_gib, avail_gib = mem
        if total_gib < 20.0 or avail_gib < 10.0:
            add(
                "系統記憶體（RAM）",
                "warn",
                f"總計 {total_gib:.1f} GiB · 目前可用 {avail_gib:.1f} GiB（建議總計 24 GiB、可用 10 GiB 以上）",
                "開始建圖前請先關閉瀏覽器與其他大型程式，並避免一次放入過多長影片。",
            )
        else:
            add("系統記憶體（RAM）", "ok", f"總計 {total_gib:.1f} GiB · 目前可用 {avail_gib:.1f} GiB")

    missing_tools = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
    add(
        "影片讀取工具",
        "ok" if not missing_tools else "fail",
        "可正常讀取無人機影片" if not missing_tools else f"找不到 {', '.join(missing_tools)}",
        "" if not missing_tools else "Ubuntu 請執行：sudo apt install ffmpeg",
    )

    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        line = gpu.stdout.strip().splitlines()[0] if gpu.returncode == 0 and gpu.stdout.strip() else ""
        if line:
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            driver = parts[1] if len(parts) > 1 else ""
            vram_mib = float(parts[2]) if len(parts) > 2 and parts[2].replace(".", "", 1).isdigit() else None
            vram_text = f" · 顯存 {vram_mib / 1024:.1f} GiB" if vram_mib else ""
            detail = f"{name}（驅動 {driver}{vram_text}）" if driver else name
            if vram_mib is not None and vram_mib < 15000:
                add(
                    "顯示卡與驅動",
                    "warn",
                    f"{detail} — 顯存小於 16 GiB，大型建圖可能吃緊",
                    "建議關閉其他佔用顯卡的程式，或將影片分小批次建圖。",
                )
            else:
                add("顯示卡與驅動", "ok", detail)
        else:
            add(
                "顯示卡與驅動",
                "fail",
                "未偵測到可用的 NVIDIA 顯示卡",
                "請確認電腦裝有 NVIDIA 顯示卡並已安裝正確驅動程式。",
            )
    except (OSError, subprocess.TimeoutExpired) as error:
        add(
            "顯示卡與驅動",
            "fail",
            f"無法讀取 NVIDIA 顯示卡資訊（{error}）",
            "請檢查主機顯示卡驅動；Windows + WSL2 請安裝支援 CUDA on WSL 的 NVIDIA 驅動。",
        )

    try:
        for path_str in (str(ROOT), str(GUI_DIR)):
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
        from acam.config import load_paths
        import jobs as _jobs

        tk = _jobs.toolkit()
        missing = [str(path) for path in load_paths().required_files().values() if not path.exists()]
        if not missing and not _jobs.find_engine_python():
            missing = ["可執行建圖引擎的 Python 環境（third_party/envs/engine）"]
        moge_missing = [
            str(tk / item)
            for item in ("envs/gluemap/bin/python", "envs/moge/bin/python", "envs/mvs/bin/python", "weights")
            if not (tk / item).exists()
        ]
        found = [name for name, absent in (("原始版", missing), ("MoGe-3", moge_missing)) if not absent]
        add(
            "建圖引擎與模型權重",
            "ok" if found else "fail",
            f"已就緒：{'、'.join(found)}" if found else "尚未安裝可用的建圖引擎",
            "" if found else "請關閉程式，在終端機的 mapping 資料夾執行 bash 安裝.sh（可重複執行），完成後再開啟程式。",
        )
        for name, absent in (("原始版", missing), ("MoGe-3", moge_missing)):
            if absent:
                missing_details.append((name, absent))
    except Exception as error:
        add("建圖引擎與模型權重", "fail", f"無法讀取引擎設定（{error}）", "請重新執行 bash 安裝.sh；仍不行請複製本報告求助。")

    meta.append(("啟動日誌", str(state / "gui.log")))
    meta.append(("安裝說明", str(ROOT / "docs/工程人員安裝說明.md")))

    has_warn = any(item["status"] == "warn" for item in items)
    if not passed:
        summary = "有項目需要處理：請照下面「需處理」項目的說明做；仍不行請複製本報告求助。"
    elif has_warn:
        summary = "基本環境檢查通過（有部分效能建議可留意）。"
    else:
        summary = "所有檢查項目皆正常，可以開始使用！"

    tag = {"ok": "正常", "warn": "建議留意", "fail": "需處理"}
    rows = [summary, ""]
    rows.extend(f"{k}　{v}" for k, v in meta[:2])
    for item in items:
        rows.append(f"[{tag[item['status']]}] {item['label']}　{item['detail']}")
        if item["fix"]:
            rows.append(f"    建議：{item['fix']}")
    for name, absent in missing_details:
        rows.append(f"    {name} 缺少　" + "、".join(absent))
    rows.extend(f"{k}　{v}" for k, v in meta[2:])
    return {
        "passed": passed,
        "summary": summary,
        "meta": meta,
        "items": items,
        "missing_details": missing_details,
        "report_text": "\n".join(rows),
    }


def diagnose() -> tuple[str, bool]:
    data = diagnose_items()
    return data["report_text"], data["passed"]


if __name__ == "__main__":
    if "--json" in sys.argv[1:]:
        data = diagnose_items()
        print(json.dumps(data, ensure_ascii=False))
        sys.exit(0 if data["passed"] else 1)
    report, passed = diagnose()
    print(report)
    sys.exit(0 if passed else 1)
