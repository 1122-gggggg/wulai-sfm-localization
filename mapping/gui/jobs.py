"""Job backend of the desktop UI: build engine commands, run them as subprocesses, read results.

No UI code and no network code here. Jobs live in acam_gui/jobs/<id>/ (job.json + log.txt).
Engines:
    original  ./run.sh        (folder of videos in; run.sh map / run.sh localize)
    moge3     ./run_moge3.sh  (videos in; sparse + MVSFormer++ dense + EDM/MegaLoc bundle)
"""
from __future__ import annotations

import codecs
import json
import logging
import math
import numpy as np
import re
import os
import sys
import shlex
import signal
import subprocess
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from acam.calibration import load_calibration  # noqa: E402
from acam.cli import safe_name as _original_map_name  # noqa: E402
from acam.videos import sideways  # noqa: E402

BUILTIN_CAMERA_PROFILE = REPO / "configs/river_intrinsics_undistorted.json"
JOBS = REPO / "acam_gui" / "jobs"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts"}
VIEWER_MAX_POINTS = 60000


def dense_center(xyz, lo, hi):
    # Mean of the fullest voxel: puts the rotation centre in the densest area.
    # `lo`/`hi` bound the robust range so runaway points cannot win the vote.
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    span = np.maximum(hi - lo, 1e-9)
    cell = np.clip(((np.asarray(xyz) - lo) / span * 24.0).astype(int), 0, 23)
    flat = (cell[:, 0] * 24 + cell[:, 1]) * 24 + cell[:, 2]
    valid = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
    if not bool(np.any(valid)):
        return (lo + hi) / 2.0
    counts = np.bincount(flat[valid], minlength=24 ** 3)
    best = int(np.argmax(counts))
    return xyz[valid][flat[valid] == best].mean(axis=0)


def read_ply_points(path: Path, *, max_points: int | None = None) -> tuple:
    """Read PLY vertices, optionally taking a bounded, evenly spaced preview."""
    kinds = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
             "int": "i4", "uint": "u4", "float": "f4", "double": "f8"}
    with path.open("rb") as stream:
        count, element, fmt = 0, "", ""
        props = []
        for _ in range(200):
            line = stream.readline(8192)
            if not line:
                raise ValueError("點雲檔頭不完整")
            parts = line.decode("ascii", errors="replace").split()
            if parts == ["end_header"]:
                break
            if len(parts) == 3 and parts[0] == "format":
                fmt = parts[1]
            if len(parts) == 3 and parts[0] == "element":
                element = parts[1]
                if element == "vertex":
                    count = int(parts[2])
                elif not count and int(parts[2]):
                    raise ValueError("不支援在頂點之前包含其他資料的 PLY")
            if parts[:1] == ["property"] and element == "vertex":
                if len(parts) != 3 or parts[1] not in kinds:
                    raise ValueError("不支援的點雲欄位")
                props.append((parts[2], kinds[parts[1]]))
        else:
            raise ValueError("點雲檔頭過長")
        names = {name for name, _ in props}
        if count < 1 or not {"x", "y", "z"} <= names:
            raise ValueError("沒有可顯示的三維頂點")
        if max_points is not None and max_points <= 0:
            raise ValueError("max_points must be positive")
        indices = (np.linspace(0, count - 1, max_points, dtype=np.int64)
                   if max_points and count > max_points else None)
        dtype = np.dtype(props)
        if fmt == "ascii":
            # Parse only the sampled rows. Still consume every declared vertex
            # so a truncated file cannot be presented as a complete map.
            def sample_lines():
                wanted = iter(indices) if indices is not None else None
                take = next(wanted, None) if wanted is not None else None
                for i in range(count):
                    line = stream.readline()
                    while line and not line.strip():
                        line = stream.readline()
                    if not line:
                        raise ValueError("點雲檔案不完整")
                    if wanted is None or i == take:
                        yield line
                        if wanted is not None:
                            take = next(wanted, None)

            raw = np.atleast_1d(np.loadtxt(sample_lines(), dtype=dtype))
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            dtype = dtype.newbyteorder("<" if fmt == "binary_little_endian" else ">")
            offset = stream.tell()
            if os.fstat(stream.fileno()).st_size - offset < count * dtype.itemsize:
                raise ValueError("點雲檔案不完整")
            if indices is None:
                raw = np.fromfile(stream, dtype=dtype, count=count)
            else:
                raw = np.memmap(stream, mode="r", dtype=dtype, offset=offset, shape=(count,))[indices]
        else:
            raise ValueError("不支援的 PLY 格式")
    xyz = np.column_stack([raw[k] for k in ("x", "y", "z")]).astype(np.float64, copy=False)
    if not np.isfinite(xyz).all():
        raise ValueError("點雲含有無效座標")
    rgb_names = next((keys for keys in (("red", "green", "blue"), ("r", "g", "b"))
                      if names.issuperset(keys)), None)
    rgb = (np.column_stack([raw[k] for k in rgb_names]).astype(np.uint8, copy=False)
           if rgb_names else np.full(xyz.shape, 160, dtype=np.uint8))
    return xyz, rgb, count


@dataclass
class CloudPreview:
    points: np.ndarray
    colors: np.ndarray
    total: int
    center: np.ndarray
    span: np.ndarray
    fit_span: float
    outlier_ratio: float

    @classmethod
    def read(cls, path: Path) -> CloudPreview:
        xyz, rgb, total = read_ply_points(path, max_points=VIEWER_MAX_POINTS)
        lo, hi = np.percentile(xyz, [1.0, 99.0], axis=0)
        return cls(xyz, rgb, total, dense_center(xyz, lo, hi), np.ptp(xyz, axis=0),
                   float(np.maximum(hi - lo, 1e-9).max()),
                   float(np.mean(((xyz < lo) | (xyz > hi)).any(axis=1))))


GUI_LOCK = JOBS.parent / "gui.lock"
_LOCK_OWNER = 0


def _gui_owner_alive(pid: int) -> bool:
    """Whether `pid` is a live process running this desktop app."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    return b"gui/app.py" in cmdline


def acquire_gui_lock(path: Path = GUI_LOCK) -> bool:
    """Single-instance guard for the desktop app: True if we now own the lock.

    A crashed previous run leaves a stale file behind; it is reclaimed when its
    PID is gone (or no longer runs this app).
    """
    global _LOCK_OWNER
    path.parent.mkdir(parents=True, exist_ok=True)
    old_pid = 0
    try:
        old_pid = int(json.loads(path.read_text(encoding="utf-8")).get("pid", 0))
    except (OSError, ValueError, AttributeError):
        old_pid = 0
    if old_pid and _gui_owner_alive(old_pid):
        return False
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    tmp.replace(path)
    _LOCK_OWNER = os.getpid()
    return True


def release_gui_lock(path: Path = GUI_LOCK) -> None:
    """Give up the lock, but only if we own it."""
    global _LOCK_OWNER
    try:
        owned = _LOCK_OWNER == os.getpid() == int(json.loads(path.read_text(encoding="utf-8")).get("pid", 0))
    except (OSError, ValueError, AttributeError):
        owned = False
    if owned:
        _LOCK_OWNER = 0
        path.unlink(missing_ok=True)

def toolkit() -> Path:
    return Path(os.environ.get("MOGE3_TOOLKIT", REPO / "third_party/moge3"))


def _original_engine_installed() -> bool:
    from acam.config import load_paths

    return all(path.exists() for path in load_paths().required_files().values())


def engine_status() -> dict[str, dict]:
    tk = toolkit()
    return {
        "moge3": {
            "label": "MoGe-3 版（稀疏＋稠密點雲＋定位包）",
            "ready": (tk / "envs/gluemap/bin/python").exists() and (tk / "weights").is_dir(),
            "hint": "先執行 moge3/scripts/setup.sh",
        },
        "original": {
            "label": "原始版（一次一個影片資料夾）",
            "ready": _original_engine_installed(),
            "hint": "先在終端機執行 bash 安裝.sh",
        },
    }


_ENGINE_PYTHON: str | None = None
_ENGINE_PYTHON_CHECKED = False


def _probe_engine_python(python: str) -> bool:
    """True if this interpreter can run the mapping engine.

    Same probe as `./run.sh doctor`: CUDA torch, pycolmap, and a patched pygluemap whose
    pybind11 ABI matches pycolmap's (a mismatched build imports fine, then fails at BA).
    """
    from acam import engine_check, runner
    from acam.config import load_paths

    status = engine_check.probe(python, env=runner.engine_env(load_paths()), timeout=90)
    if not status.ok:
        logging.getLogger(__name__).warning("engine python %s rejected: %s", python, "; ".join(status.problems))
    return status.ok


def _configured_engine_python() -> str:
    """`paths.python` from acam.toml (the engine install's own record), if any."""
    from acam.config import _toml

    value = _toml().get("paths", {}).get("python")
    return str(Path(value).expanduser()) if value else ""


def find_engine_python() -> str | None:
    """Pick an interpreter for engine commands, cached per GUI process.

    Order: $ACAM_PYTHON (explicit choice wins) → acam.toml paths.python → the env built by 安裝.sh →
    MoGe-3 toolkit env → well-known conda-style envs → the GUI's own interpreter. Returns None
    when nothing on this machine can run the engine.
    """
    global _ENGINE_PYTHON, _ENGINE_PYTHON_CHECKED
    if _ENGINE_PYTHON_CHECKED:
        return _ENGINE_PYTHON
    home = Path.home()
    candidates = [
        os.environ.get("ACAM_PYTHON") or "",
        _configured_engine_python(),
        str(REPO / "third_party/envs/engine/bin/python"),
        str(toolkit() / "envs/gluemap/bin/python"),
        str(home / "micromamba/envs/gluemap/bin/python"),
        str(home / "miniconda3/envs/gluemap/bin/python"),
        str(home / "anaconda3/envs/gluemap/bin/python"),
        sys.executable,
    ]
    _ENGINE_PYTHON = next(
        (c for c in dict.fromkeys(candidates) if c and Path(c).is_file() and _probe_engine_python(c)), None)
    _ENGINE_PYTHON_CHECKED = True
    return _ENGINE_PYTHON


def reset_engine_python_cache() -> None:
    """Forget the cached probe (tests only)."""
    global _ENGINE_PYTHON, _ENGINE_PYTHON_CHECKED
    _ENGINE_PYTHON, _ENGINE_PYTHON_CHECKED = None, False

STAGES = (("screening", "篩選"), ("preprocessing", "前處理"), ("mapping", "建圖"),
          ("densification", "稠密化"), ("report", "報告"), ("packing", "打包"))
STAGE_GUIDE = {
    "screening": ("檢查影片品質", "檢查畫面清晰度、亮度與檔案是否可正常讀取"),
    "preprocessing": ("擷取關鍵畫面", "自動從影片中挑出適合建圖的清晰畫面"),
    "mapping": ("建立 3D 地圖", "比對多支影片的共同特徵，計算 3D 場景與相機位置"),
    "densification": ("產生精細稠密模型", "補齊每個區域的 3D 細節，讓場景更完整"),
    "report": ("產生品質報告", "檢查各影片是否連通、統計成功對齊的畫面比例"),
    "packing": ("整理交付檔案", "打包結果檔案以供巡航定位或搬移使用"),
}
_TQDM = re.compile(r"(\d+)%\|[^\r\n]*? (\d+)/(\d+) \[([0-9:.]+)<([0-9:.]+)")
_STAGE_MARK = re.compile(r"\[([0-4])/4\]")
_DENSE_MARK = re.compile(r"===\s*densification", re.IGNORECASE)
_ETA_HINT = re.compile(r"~([0-9.]+ h)")
_REFINE = re.compile(r"Refinement iteration (\d+)/(\d+)")
_BA_ROUND = re.compile(r"=== Iteration (\d+)/(\d+) ===")
_BA_START = re.compile(r"Starting iterative BA with")
_TRIANGULATED = re.compile(r"triangulate_points produced")
_CERES_DONE = re.compile(r"Ceres Solver Report")
_TRACKS_DONE = re.compile(r"Established (\d+) tracks from (\d+) observations")
_CONCAT = re.compile(r"Concatenating tracks")
_CORR = re.compile(r"Constructing correspondences")
_DICT = re.compile(r"Adding points to dictionary")
_PROF = re.compile(r"\[Profiling\] Iteration")
_RETRI = re.compile(r"Retriangulation and Global bundle adjustment")
_TRI_IMG = re.compile(r"Triangulating image #(\d+)")
_MERGED = re.compile(r"Created merged database with (\d+) images")
_TRI_LINE = re.compile(r"^[IW](\d{4})(\d{2})(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.\d+)?[^\n]*?Triangulating image #\d+ \((\d+)\)", re.MULTILINE)
_ROUND_TS = re.compile(r"\[(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}),\d+\][^\n]*?=== Iteration (\d+)/(\d+) ===")
_CERES_TS = re.compile(r"\[(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}),\d+\][^\n]*?Ceres Solver Report")
_PROF_BA = re.compile(r"\[Profiling\] Iteration \d+:.*?ba=([\d.]+)s")


def parse_progress(log_text: str) -> dict:
    """Turn the tail of a job log into a progress summary for the GUI.

    Returns stage checklist state, the last tqdm-style counter (if any),
    and the mapping time estimate printed by the engine. Pure function.
    """
    # [N/4] markers map to stages 0,1,2,4,5; a densification banner means stage 3.
    events = [(m.start(), {0: 0, 1: 1, 2: 2, 3: 4, 4: 5}[int(m.group(1))])
              for m in _STAGE_MARK.finditer(log_text)]
    events += [(m.start(), 3) for m in _DENSE_MARK.finditer(log_text)]
    stage = max(events, key=lambda e: e[0])[1] if events else None
    tqdm = _TQDM.findall(log_text.replace("\r", "\n"))
    percent = done = total = elapsed = remaining = None
    if tqdm:
        percent, done, total, elapsed, remaining = tqdm[-1]
        percent, done, total = int(percent), int(done), int(total)
    estimate = None
    hint = _ETA_HINT.search(log_text)
    if hint:
        estimate = hint.group(1)
    return {"stage": stage, "percent": percent, "done": done, "total": total,
            "elapsed": elapsed, "remaining": remaining, "estimate": estimate}

def engine_log_path(job: dict) -> Path | None:
    """Engine-side mapping.log for a map job (None when not created yet)."""
    try:
        cand = Path(job.get("result_dir", "")).expanduser() / "acam" / "logs" / "mapping.log"
    except (TypeError, ValueError):
        return None
    return cand if cand.is_file() else None


def read_engine_log_tail(job: dict, size: int = 200000) -> tuple[str, float | None]:
    """Last `size` bytes of mapping.log plus log age in seconds (None when missing)."""
    path = engine_log_path(job)
    if path is None:
        return "", None
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - size))
            text = stream.read().decode("utf-8", "replace")
        return text, time.time() - path.stat().st_mtime
    except OSError:
        return "", None


def _log_epoch(year: str, month: str, day: str, hour: str, minute: str, second: str) -> float:
    return time.mktime((int(year), int(month), int(day), int(hour), int(minute), int(second), 0, 0, -1))


def parse_mapping_phase(text: str, now: float | None = None) -> dict:
    """Human-readable sub-stage inside [2/4] mapping, with measured remaining time.

    The job log's tqdm bar freezes at 226/226 100% once track concatenation
    finishes, while Ceres BA runs for minutes with no new tqdm line. This
    reads mapping.log so the GUI can say "BA running" instead of looking stuck,
    and derives remaining time from the log itself:
    triangulation rate comes from glog timestamps on the Triangulating lines,
    BA rounds are predicted from the previous completed round (or the last
    [Profiling] ba= seconds). `now` is injectable for tests; pass None to use
    the wall clock. Extra keys (done/total/rate_per_s/elapsed_s/remaining_s)
    are None when the tail does not support them.
    """
    blank = {"phase": None, "in_ba": False, "done": None, "total": None,
             "rate_per_s": None, "elapsed_s": None, "remaining_s": None, "round": None}
    if not text:
        return blank
    if now is None:
        now = time.time()
    refines = _REFINE.findall(text)
    rounds = _BA_ROUND.findall(text)
    order: list[tuple[int, str]] = []
    for rx, name in ((_DICT, "dict"), (_CORR, "corr"), (_CONCAT, "concat"),
                     (_TRACKS_DONE, "tracks"), (_REFINE, "refine"),
                     (_TRIANGULATED, "tri"), (_BA_START, "ba"),
                     (_BA_ROUND, "round"), (_CERES_DONE, "ceres"), (_PROF, "prof"),
                     (_TRI_IMG, "tri_img"), (_RETRI, "retri")):
        found = list(rx.finditer(text))
        if found:
            order.append((found[-1].start(), name))
    last = max(order)[1] if order else ""
    refine = f"{refines[-1][0]}/{refines[-1][1]}" if refines else None
    rnd = f"{rounds[-1][0]}/{rounds[-1][1]}" if rounds else None
    if last in ("ba", "round", "ceres") and refine:
        phase = f"全域優化 {refine} · 精細校正（BA）第 {rnd} 輪運算中" if rnd else f"全域優化 {refine} · 精細校正（BA）運算中"
        out = dict(blank, phase=phase, in_ba=True, round=rnd)
        starts = [(m.start(), _log_epoch(*m.groups()[:6])) for m in _ROUND_TS.finditer(text)]
        dones = [(m.start(), _log_epoch(*m.groups()[:6])) for m in _CERES_TS.finditer(text)]
        if starts:
            out["elapsed_s"] = max(0.0, now - starts[-1][1])
            prev: float | None = None
            for pos, t0 in reversed(starts[:-1] if len(starts) > 1 else starts):
                nxt = next((t1 for p1, t1 in dones if p1 > pos), None)
                if nxt is not None and nxt > t0:
                    prev = nxt - t0
                    break
            if prev is None:
                prof = _PROF_BA.findall(text)
                prev = float(prof[-1]) if prof else None
            if prev is not None:
                out["remaining_s"] = max(0.0, prev - out["elapsed_s"])
        return out
    if last in ("retri", "tri_img"):
        total = int(_MERGED.findall(text)[-1]) if _MERGED.findall(text) else None
        samples = [(_log_epoch(*m.groups()[:6]), int(m.groups()[6])) for m in _TRI_LINE.finditer(text)]
        out = dict(blank, in_ba=True)
        if samples:
            out["done"] = samples[-1][1] + 1
            out["total"] = total
            if len(samples) > 1 and samples[-1][0] > samples[0][0]:
                out["rate_per_s"] = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
            if total and out["rate_per_s"]:
                out["remaining_s"] = max(0.0, (total - out["done"]) / out["rate_per_s"])
        where = f"（第 {out['done']}／{total} 張）" if out["done"] and total else ""
        if not where:
            imgs = _TRI_IMG.findall(text)
            where = f"（第 {imgs[-1]} 張）" if imgs else ""
        base = f"全域優化 {refine} · 重建 3D 點與整體校正" if refine else "重建 3D 點與整體校正中"
        return dict(out, phase=base + where)
    if last == "tri":
        return dict(blank, phase=f"全域優化 {refine} · 計算 3D 空間點" if refine else "計算 3D 空間點中")
    if last == "refine":
        return dict(blank, phase=f"全域優化 {refine} 開始" if refine else "全域優化中")
    if last == "prof":
        return dict(blank, phase=f"全域優化 {refine} 本輪完成" if refine else "本輪優化完成")
    if last == "tracks":
        m = _TRACKS_DONE.findall(text)[-1]
        return dict(blank, phase=f"影像軌跡完成（共 {m[0]} 條），即將進入全域優化")
    if last == "concat":
        return dict(blank, phase="串接影像軌跡中（完成後將自動進入精細校正，畫面短暫停住屬正常現象）")
    if last == "corr":
        return dict(blank, phase="比對影像特徵對應中")
    if last == "dict":
        return dict(blank, phase="建立影像特徵索引中")
    return blank


def read_log_tail(job_id: str, size: int = 50000) -> str:
    """Last `size` bytes of a job log (cheap to call every second)."""
    path = job_dir(job_id) / "log.txt"
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - size))
            return stream.read().decode("utf-8", "replace")
    except OSError:
        return ""

def loc_python() -> str:
    return os.environ.get("LOC_PYTHON") or str(toolkit() / "envs/gluemap/bin/python")


def safe_name(text: str, default: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in text).strip("._-") or default


# ------------------------------------------------------------------------------------------------ job files
def job_dir(job_id: str) -> Path:
    if not job_id.isalnum():
        raise ValueError("bad job id")
    return JOBS / job_id


def read_job(job_id: str) -> dict:
    return json.loads((job_dir(job_id) / "job.json").read_text(encoding="utf-8"))


def write_job(job: dict) -> None:
    path = job_dir(job["id"]) / "job.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def list_jobs(cache: dict | None = None) -> list[dict]:
    """The GUI can reuse unchanged records between polls. Writes use atomic replace."""
    records = []
    current = {}
    for folder in sorted(JOBS.iterdir(), reverse=True) if JOBS.is_dir() else ():
        path = folder / "job.json"
        try:
            if cache is None:
                record = json.loads(path.read_text(encoding="utf-8"))
            else:
                stat = path.stat()
                stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                old = cache.get(path)
                record = old[1] if old and old[0] == stamp else json.loads(path.read_text(encoding="utf-8"))
                current[path] = (stamp, record)
            records.append(record)
        except (OSError, ValueError):
            continue
    if cache is not None:
        cache.clear()
        cache.update(current)
    return records


def mark_interrupted() -> None:
    """Record queued and running jobs left behind by the previous app process."""
    for job in list_jobs():
        if job.get("status") in ("running", "queued"):
            job["status"] = "interrupted"
            job.pop("stop_requested", None)
            write_job(job)


_LOG_READ_BYTES = 64 * 1024


def read_log(
    job_id: str, offset: int | None, *, final: bool = False
) -> tuple[str, int | None]:
    """Read at most 64 KiB and return the byte offset of the next unread data.

    None starts at the recent tail, as does an offset beyond a truncated log.
    Incomplete UTF-8 stays unread unless final is set and this read reaches EOF.
    A missing log leaves the offset unchanged.
    """
    path = job_dir(job_id) / "log.txt"
    try:
        with path.open("rb", buffering=0) as stream:
            end = stream.seek(0, os.SEEK_END)
            if offset is None or offset > end:
                start = max(0, end - _LOG_READ_BYTES)
                align_tail = start > 0
            else:
                start = offset
                align_tail = False
            if start == end:
                return "", start
            stream.seek(start)
            data = stream.read(min(_LOG_READ_BYTES, end - start))
    except FileNotFoundError:
        return "", offset

    if align_tail:
        # The tail window may begin in the middle of a UTF-8 character.
        skip = 0
        while skip < min(3, len(data)) and data[skip] & 0xC0 == 0x80:
            skip += 1
        if skip:
            start += skip
            data = data[skip:]

    text, consumed = codecs.utf_8_decode(data, "replace", final and start + len(data) == end)
    return text, start + consumed


# ------------------------------------------------------------------------------------------------ commands
def stage_selection(videos: list[Path], dest: Path) -> Path:
    """Hard-link the user's hand-picked videos into one folder for the original engine.

    The original entry point only accepts a single video folder, so free
    file/folder picking is staged here (names preserved, collisions suffixed
    with _2, _3, ...). Hard links, never symlinks: the engine refuses those.
    """
    dest.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for video in videos:
        base = safe_name(video.stem, "video")
        cand = f"{base}{video.suffix}"
        index = 2
        while cand in used:
            cand = f"{base}_{index}{video.suffix}"
            index += 1
        used.add(cand)
        target = dest / cand
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            os.link(video, target)
        except OSError:
            shutil.copy2(video, target)  # cross-device fallback
    return dest

def _scan_dir_videos(directory: Path, max_depth: int = 3) -> list[Path]:
    """Find videos directly in `directory`; if none, search immediate subfolders."""
    direct = sorted(p for p in directory.iterdir() if p.suffix.lower() in VIDEO_EXT and p.is_file())
    if direct:
        return direct
    nested: list[Path] = []
    queue: deque[tuple[Path, int]] = deque([(directory, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth >= max_depth:
            continue
        try:
            children = sorted(current.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name.startswith("."):
                continue
            if child.is_file() and child.suffix.lower() in VIDEO_EXT:
                nested.append(child)
            elif child.is_dir() and not child.is_symlink():
                queue.append((child, depth + 1))
    return nested


def expand_videos(entries: list[str]) -> list[Path]:
    found: list[Path] = []
    for entry in entries:
        path = Path(entry).expanduser()
        if not path.exists():
            raise ValueError(f"路徑不存在: {entry}")
        if path.is_dir():
            found += _scan_dir_videos(path)
        else:
            found.append(path)
    if not found:
        raise ValueError("沒有找到影片")
    unique: dict[Path, Path] = {}
    for video in found:
        unique.setdefault(video.resolve(), video)
    return list(unique.values())


def map_output_status(out_raw: str, name_raw: str) -> str | None:
    """Why out/name cannot start a fresh map (None when free to use).

    result_dir is out/name with no uniqueness, and the engine resumes from
    existing caches. A same-name rerun with different videos would silently
    reuse the old map, so a fresh task must pick another name (or the old
    folder must be deleted first). Unfinished runs continue with 續跑, which
    does not ask here.
    """
    base = Path(out_raw or "").expanduser() / safe_name(name_raw or "site", "site")
    if not base.is_dir():
        return None
    try:
        data = json.loads((base / "map_report.json").read_text(encoding="utf-8"))
        if data.get("images_total"):
            link = "各影片相連" if data.get("connected") else "多段不相連"
            return (f"「{base.name}」已有完成的建圖（{data.get('images_registered', '?')}/"
                    f"{data.get('images_total', '?')} 張，{link}）：換個任務名稱，或刪掉 {base} 再跑")
    except (OSError, ValueError):
        pass
    for marker in ("MAP_REPORT.md", "map/sparse_rgb.ply", "pipeline_receipt.json"):
        if (base / marker).exists():
            return f"「{base.name}」已有建圖輸出（{marker}）：換個任務名稱，或刪掉 {base} 再跑"
    if (base / "run/receipts/direct_preprocessing.json").is_file():  # the engine would reuse the earlier videos
        return f"「{base.name}」已有做到一半的建圖：要接續請在任務列表按「續跑」，要用新的影片請換個任務名稱"
    return None


def camera_profiles_dir() -> Path:
    home = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return home / "a_click_a_map" / "cameras"


def import_camera_profile(source: Path) -> Path:
    """Save a local copy without changing any profile already used by another job."""
    profile = load_calibration(source)
    directory = camera_profiles_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{safe_name(source.stem, 'camera')}.json"
    try:
        with target.open("x", encoding="utf-8") as stream:
            json.dump(profile, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError:
        if load_calibration(target) != profile:
            raise ValueError("已有同名但內容不同的相機設定，請先重新命名來源 JSON")
    return target


def calibrate_camera(video: Path) -> Path:
    """Make a camera profile from a chessboard video; the engine env has OpenCV, the GUI's Python may not."""
    python = find_engine_python()
    if not python:
        raise ValueError("建圖引擎沒有安裝完整：請在終端機的 mapping 資料夾重新執行 bash 安裝.sh，再重開程式")
    directory = camera_profiles_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{safe_name(video.stem, 'camera')}.json"
    if target.exists():
        raise ValueError(f"已有同名的相機設定「{target.stem}」，請先把影片改成別的檔名")
    done = subprocess.run([python, "-m", "acam.camera", "calibrate", str(video), "--out", str(target)],
                          cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0:
        raise ValueError(done.stderr.strip()[-600:] or "校正失敗")
    return target


def export_camera_choice(map_dir: str | Path) -> str:
    """Which camera an export may be localized with: "map" (it was filmed with the built-in ANAFI),
    "anafi" (its picture cannot be localized directly: the localization side neither corrects lenses nor
    accepts another shape than 1280x720) or "ask"."""
    try:
        used = load_calibration(Path(map_dir) / "acam/intrinsics.json")
    except (OSError, ValueError):
        return "map"
    if used["K"] == load_calibration(BUILTIN_CAMERA_PROFILE)["K"]:
        return "map"
    widescreen = used["image_width"] * 720 == used["image_height"] * 1280
    return "ask" if widescreen and not used.get("raw_lens") else "anafi"


def _camera_choice(request: dict) -> Path | None:
    """Return the selected file, or None only for an explicit MoGe-3 opt-in."""
    engine = request.get("engine")
    raw = (request.get("intrinsics") or "").strip()
    if request.get("auto_calibrate") is True:
        if engine != "moge3" or raw:
            raise ValueError("只有 MoGe-3 可單獨選擇自動估算，不可同時指定標定檔")
        path = None
    elif raw:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"找不到標定檔：{path}")
    else:
        message = "請在「相機設定」選擇或匯入標定；原始版不會自動標定" if engine == "original" else "請選擇相機設定或明確選擇自動估算"
        raise ValueError(message)
    if not request.get("_resume") and request.get("camera_confirmed") is not True:
        raise ValueError("請確認同批影片使用同一相機、鏡頭與錄影模式；否則請分批建圖")
    return path


def uses_approximate_calibration(job: dict) -> bool:
    base = Path(job["result_dir"])
    for receipt in (base / "map/map_receipt.json", base / "pipeline_receipt.json"):
        try:
            data = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(source := data.get("calibration_source"), str):
            return source.startswith("APPROXIMATE_")
    return False


def validate_map_request(request: dict) -> tuple[bool, str]:
    """Lightweight pre-flight check for the 建圖 form: (ready, reason).

    Cheap (a few stat calls, no decoding); the GUI calls this on every tick to
    enable/disable the start button. `build_map_command` enforces the same rules.
    """
    engine = request.get("engine")
    entries = [e.strip() for e in request.get("videos", []) if e.strip()]
    if not entries:
        return False, "還沒加入影片：先按「加入資料夾」或「加入影片檔」"
    if not (request.get("name") or "").strip():
        return False, "任務名稱不能空白"
    if not (request.get("out") or "").strip():
        return False, "輸出位置不能空白"
    if engine not in ("original", "moge3"):
        return False, "未知的建圖方式"
    taken = map_output_status(request.get("out"), _map_name(request.get("name"), engine))
    if taken:
        return False, taken
    try:
        count = len(expand_videos(entries))
        path = _camera_choice(request)
    except (OSError, ValueError) as error:
        return False, str(error)
    if engine == "original" and request.get("dense") and mvs_weights() is None:
        return False, "缺 MVSFormer++ 權重：請先安裝權重，或取消「產生稠密點雲」"
    camera = "自動估算（未驗證）" if path is None else request.get("camera_profile") or path.stem
    extra = "＋稠密點雲" if request.get("dense") else ""
    return True, f"就緒：共 {count} 部影片{extra} · {camera}"


def mvs_weights() -> tuple[Path, Path] | None:
    """MVSFormer++ checkpoint + config if the user supplied both files."""
    base = REPO / "third_party/mvsformerpp"
    ckpt = Path(os.environ.get("ACAM_MVS_CHECKPOINT", base / "weights/model_best.pth")).expanduser()
    cfg = Path(os.environ.get("ACAM_MVS_CONFIG", base / "weights/config.json")).expanduser()
    if ckpt.is_file() and cfg.is_file():
        return ckpt, cfg
    return None


APPROVAL_FILE = ".acam_map_approved.json"


def map_pointcloud(job: dict) -> Path | None:
    """The inspectable RGB point cloud of a finished map job, if it exists."""
    base = Path(job.get("result_dir", ""))
    if job["engine"] == "moge3":
        cand = base / "map/sparse_rgb.ply"
    else:
        cand = base / "run/products/map/original_rgb.ply"
    return cand if cand.is_file() else None


def is_map_approved(map_dir: str | Path) -> tuple[bool, dict]:
    """Whether this map folder was confirmed good in the 3D inspection view."""
    path = Path(map_dir).expanduser() / APPROVAL_FILE
    try:
        return True, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, {}


def approve_map(map_dir: str | Path, info: dict | None = None) -> dict:
    """Record the operator's map inspection approval inside the map folder."""
    marker = {"approved_at": time.time(), **(info or {})}
    path = Path(map_dir).expanduser() / APPROVAL_FILE
    path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
    return marker

def validate_cruise_request(request: dict) -> tuple[bool, str]:
    """Lightweight pre-flight check for the 巡航定位 form: (ready, reason)."""
    engine = request.get("engine")
    if engine not in ("original", "moge3"):
        return False, "未知的建圖方式"
    if not request.get("video", "").strip():
        return False, "還沒選擇巡航影片"
    if not Path(request.get("video", "")).expanduser().is_file():
        return False, f"找不到巡航影片：{request.get('video', '')}"
    if not request.get("map", "").strip():
        return False, "還沒選擇已建好的地圖"
    if not Path(request.get("map") or "").expanduser().is_dir():
        return False, f"找不到地圖資料夾：{request.get('map', '')}"
    approved, _ = is_map_approved(Path(request.get("map") or "").expanduser())
    if not approved:
        return False, "這張地圖還沒檢查確認：先在建圖結果打開 3D 檢視，確認沒問題後按「✓ 確認地圖可用」"
    return True, "就緒：按「開始巡航定位」"

def _map_name(raw: str | None, engine: str) -> str:
    name = safe_name(raw or "site", "site")
    # The original CLI applies an additional ASCII-only normalization.
    return _original_map_name(name) if engine == "original" else name


def _map_destination(request: dict) -> Path:
    out = Path(request.get("out") or REPO / "acam_out").expanduser().resolve()
    return out / _map_name(request.get("name"), request["engine"])


def build_map_command(request: dict, job_id: str) -> tuple[list[str], dict]:
    engine = request["engine"]
    entries = [e.strip() for e in request.get("videos", []) if e.strip()]
    if not entries:
        raise ValueError("請加入影片")
    destination = _map_destination(request)
    out, name = destination.parent, destination.name
    if not request.get("_resume"):
        taken = map_output_status(str(out), name)
        if taken:
            raise ValueError(taken)
    if engine not in ("original", "moge3"):
        raise ValueError("未知引擎")
    videos = expand_videos(entries)
    path = _camera_choice(request)
    meta = {"name": name, "result_dir": str(destination)}
    if path is not None:
        try:
            payload = load_calibration(path)
        except (OSError, ValueError) as error:
            raise ValueError(f"標定檔無效：{error}") from error
        if engine == "moge3" and payload.get("raw_lens"):
            raise ValueError("「校正新相機」做的設定只支援原始版引擎，請改選「原始版」")
        snapshot = job_dir(job_id) / "intrinsics.json"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        meta["calibration_file"] = str(snapshot.resolve())
        calibration_args = ["--intrinsics", meta["calibration_file"]]
    else:
        calibration_args = ["--auto_calibrate"]
    if engine == "original":
        try:
            staged = stage_selection(videos, job_dir(job_id) / "selection")
        except OSError as error:
            raise ValueError(f"準備影片失敗（硬碟空間或權限）：{error}")
        cmd = [str(REPO / "run.sh"), "map", str(staged.resolve()), "--out", str(out), "--name", name,
               "--no-pack"]
        if request.get("dense"):
            cmd += ["--dense"]
    else:
        cmd = [str(REPO / "run_moge3.sh"), *[str(v.resolve()) for v in videos], "--output", meta["result_dir"]]
        if not request.get("dense", True):
            cmd.append("--skip-dense")
    return [*cmd, *calibration_args], meta


def map_bundle(map_dir: str | Path) -> Path | None:
    """The packed transfer bundle of a map folder, if the user chose to pack it."""
    bundles = sorted(Path(map_dir).expanduser().glob("*_bundle.tar.zst"))
    return bundles[-1] if bundles else None


def build_pack_command(map_dir: str | Path, job_id: str) -> tuple[list[str], dict]:
    """Pack a finished map run into its transfer bundle (runs after user approval)."""
    base = Path(map_dir).expanduser().resolve()
    run = base / "run"
    if not run.is_dir():
        raise ValueError("找不到這張地圖的 run 資料夾，無法打包")
    name = f"{base.name}_bundle"
    cmd = [str(REPO / "run.sh"), "pack", str(run), "--out", str(base), "--name", name]
    return cmd, {"name": f"{base.name} 打包", "result_dir": str(base)}


def delivery_site(map_dir: str | Path) -> Path:
    base = Path(map_dir).expanduser().resolve()
    site_id = re.sub(r"[^A-Za-z0-9._-]+", "_", base.name)[:64].strip("._-") or "site"
    return base / "場域交付" / site_id


def delivery_archive(map_dir: str | Path) -> Path:
    """The one file that goes to the localization computer."""
    base = Path(map_dir).expanduser().resolve()
    return base / "場域交付" / f"定位地圖_{base.name}.zip"


def _build_export_command(map_dir: str | Path, query_intrinsics: str = "") -> tuple[list[str], dict]:
    base = Path(map_dir).expanduser().resolve()
    run = base / "run"
    if not run.is_dir() or not is_map_approved(base)[0]:
        raise ValueError("找不到已確認的建圖成果，請先完成 3D 檢查")
    archive = delivery_archive(base)
    cmd = [str(REPO / "run.sh"), "export-site", str(run), "--out", str(archive.parent),
           "--display-name", base.name, "--zip", "--zip-name", archive.name, "--replace"]
    if query_intrinsics:
        cmd += ["--query-intrinsics", query_intrinsics]
    return cmd, {"name": base.name, "result_dir": str(archive)}


def _dir_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file() and not path.is_symlink())


def _archive_row(path: Path) -> dict:
    return {"label": "給定位電腦的地圖 ZIP", "path": str(path), "size": human(path.stat().st_size)}


def export_result(job: dict) -> list[dict]:
    if job["status"] != "done":
        return []
    site = Path(job["result_dir"])
    if site.is_file() and site.suffix == ".zip":
        return [_archive_row(site)]
    profile = site / "site_profile.json"
    folders = [site / name for name in ("map", "localization", "model", "keyframes")]
    if not profile.is_file() or not all(folder.is_dir() for folder in folders):
        return []
    paths = [profile]
    for folder in folders:
        paths.extend(sorted(folder.iterdir()))
    rows = []
    total = 0
    for path in paths:
        size = _dir_size(path) if path.is_dir() else path.stat().st_size
        total += size
        rows.append({"label": path.relative_to(site).as_posix(), "path": str(path), "size": human(size)})
    return [{"label": "搬這整個場域資料夾", "path": str(site), "size": human(total)}, *rows]


def pack_result(job: dict) -> list[dict]:
    bundle = map_bundle(job.get("result_dir", ""))
    if bundle is None:
        return []
    return [{"label": "建圖轉接包（非場域匯入）", "path": str(bundle), "size": human(bundle.stat().st_size)}]


def build_cruise_command(request: dict, job_id: str) -> tuple[list[str] | str, dict]:
    engine = request["engine"]
    video = Path(request.get("video", "")).expanduser()
    if not video.is_file():
        raise ValueError("找不到巡航影片")
    map_dir = Path(request.get("map") or "").expanduser()
    if not map_dir.is_dir():
        raise ValueError("找不到地圖資料夾")
    approved, _ = is_map_approved(map_dir)
    if not approved:
        raise ValueError("這張地圖還沒檢查確認：先在建圖結果打開 3D 檢視，確認沒問題後按「✓ 確認地圖可用」")
    route = safe_name(request.get("route") or video.stem, "route")
    out = job_dir(job_id) / "cruise"
    meta = {"name": route, "result_dir": str(out)}
    if engine == "original":
        run_dir = map_dir / "run" if (map_dir / "run").is_dir() else map_dir
        return [str(REPO / "run.sh"), "localize", str(run_dir.resolve()), str(video.resolve()), "--out", str(out)], meta
    bundle = map_dir / "localization/bundle" if (map_dir / "localization/bundle").is_dir() else map_dir
    if not (bundle / "run_localize.py").is_file():
        raise ValueError("moge3 地圖資料夾需含 localization/bundle（或直接選 bundle）")
    py = shlex.quote(loc_python())
    script = (
        f"cd {shlex.quote(str(bundle.resolve()))} && "
        f"{py} install.py && "
        f"{py} run_localize.py --video {shlex.quote(str(video.resolve()))} --route {shlex.quote(route)} --output {shlex.quote(str(out))}"
    )
    return script, meta

def resume_request(job: dict) -> dict:
    """Rebuild the submit request from a finished job so it reruns with the same settings.

    Map reruns reuse the same out/name, so the engine resumes from finished
    stage caches instead of redoing them. Cruise reruns are quick anyway.
    """
    request = dict(job.get("request", {}))
    request.update(kind=job.get("kind"), engine=job.get("engine"))
    request["_resume"] = True  # same out/name on purpose: continue from stage caches
    if request.get("kind") == "map":
        if snapshot := job.get("calibration_file"):
            request["intrinsics"] = snapshot
        elif "auto_calibrate" not in request:
            # Preserve the original settings of records made before explicit camera choice.
            if job.get("engine") == "original":
                stored = Path(job.get("result_dir") or "") / "acam/intrinsics.json"
                if job.get("result_dir") and stored.is_file():
                    request["intrinsics"] = str(stored)
                elif not request.get("intrinsics"):
                    request["intrinsics"] = str(BUILTIN_CAMERA_PROFILE)
            elif not request.get("intrinsics"):
                request["auto_calibrate"] = True
    return request

def resume_plan(job: dict) -> list[tuple[str, str]]:
    """What a 續跑 will skip vs redo, from the artifacts on disk.

    Returns [(stage, action)] with action in ("skip", "reuse", "redo").
    Mirrors the engine's own resume checks (receipts, validated caches,
    finished model) so the operator knows before pressing resume how much
    compute is saved. Post-star matching/BA have no checkpoint upstream and
    always redo — that is stated, not hidden.
    """
    if job.get("kind") != "map":
        return [("巡航定位", "redo")]
    base = Path(job.get("result_dir", "")).expanduser()
    plan: list[tuple[str, str]] = []
    plan.append(("前處理 keyframes", "skip" if (base / "run/receipts/direct_preprocessing.json").is_file() else "redo"))
    glues = sorted((base / "workspace").glob("work_*/gluemap")) if (base / "workspace").is_dir() else []
    glue = glues[-1] if glues else None
    twoview = glue is not None and (glue / "twoview_result.pth").is_file() and (glue / "twoview_result.pth").stat().st_size > 0
    star = glue is not None and (glue / "star_result.pth").is_file() and (glue / "star_result.pth").stat().st_size > 0
    sift = glue is not None and (glue / "database_sift.db").is_file() and (glue / "database_sift.db").stat().st_size > 0
    plan.append(("雙視角幾何快取", "reuse" if twoview else "redo"))
    plan.append(("特徵/配對快取", "reuse" if star else "redo"))
    plan.append(("SIFT 資料庫", "reuse" if sift else "redo"))
    model = base / "run/artifacts/mapping/edm/model"
    done_model = model.is_dir() and (model / "images.bin").is_file() and (model / "points3D.bin").is_file()
    plan.append(("GlueMap 匹配＋BA", "skip" if done_model else "redo"))
    dense = (base / "run/products/map/dense/dense_receipt.json").is_file() and (base / "run/products/map/dense/dense.ply").is_file()
    plan.append(("稠密點雲", "skip" if dense else "redo"))
    return plan


# ------------------------------------------------------------------------------------------------ running
@dataclass
class _QueueItem:
    job: dict
    cmd: list[str] | str
    target: Path | None


_QUEUE_CHANGED = threading.Condition()
_SUBMIT_LOCK = threading.Lock()
_waiting: deque[_QueueItem] = deque()
_active: _QueueItem | None = None
_worker: threading.Thread | None = None


def _persist_status(job: dict) -> None:
    try:
        write_job(job)
    except OSError:
        # A disk failure must not prevent termination or hold the queue slot.
        logging.getLogger(__name__).exception("Could not save desktop job %s", job["id"])


def _finish_locked(item: _QueueItem, status: str, **fields) -> None:
    global _active
    item.job.pop("stop_requested", None)
    item.job.update(status=status, finished=time.time(), **fields)
    _persist_status(item.job)
    if _active is item:
        _active = None
        _QUEUE_CHANGED.notify_all()


def _run(item: _QueueItem) -> None:
    job, cmd = item.job, item.cmd
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUNBUFFERED"] = "1"
    if job.get("engine_python"):
        env["ACAM_PYTHON"] = job["engine_python"]
    proc = None
    try:
        with (job_dir(job["id"]) / "log.txt").open("ab", buffering=0) as log:
            command = cmd if isinstance(cmd, str) else shlex.join(cmd)
            log.write(f"$ {command}\n".encode())
            with _QUEUE_CHANGED:
                if job.get("stop_requested"):
                    _finish_locked(item, "stopped")
                    return
            proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), executable="/bin/bash" if isinstance(cmd, str) else None,
                                    stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO, start_new_session=True)
    except (OSError, ValueError) as error:
        fields: dict[str, str | int] = {"error": str(error)}
        if proc is not None:
            _kill_tree(proc.pid)
            fields["exit_code"] = proc.wait()
        with _QUEUE_CHANGED:
            _finish_locked(item, "stopped" if job.get("stop_requested") else "failed", **fields)
        return

    # The worker alone reaps subprocesses. Serialize the reap with stop
    # requests, so tree termination never signals an already-reaped PID.
    with _QUEUE_CHANGED:
        job["pid"] = proc.pid
        _persist_status(job)
        while not job.get("stop_requested"):
            code = proc.poll()
            if code is not None:
                _finish_locked(item, "done" if code == 0 else "failed", exit_code=code)
                return
            _QUEUE_CHANGED.wait(timeout=0.1)
    _kill_tree(proc.pid)
    code = proc.wait()
    with _QUEUE_CHANGED:
        _finish_locked(item, "stopped", exit_code=code)


def _run_queue() -> None:
    global _active
    while True:
        with _QUEUE_CHANGED:
            _QUEUE_CHANGED.wait_for(lambda: _waiting)
            item = _active = _waiting.popleft()
            item.job["status"] = "running"
            try:
                write_job(item.job)
            except OSError as error:
                _finish_locked(item, "failed", error=str(error))
                continue
        _run(item)


def _requested_target(kind: str, request: dict) -> Path | None:
    if kind == "map":
        return _map_destination(request).resolve()
    if kind == "export":
        return delivery_archive(request["map"]).resolve()
    if kind == "pack":
        return Path(request["map"]).expanduser().resolve()
    return None


def _require_free_target_locked(target: Path | None) -> None:
    if target is not None and (
        (_active is not None and _active.target == target) or any(item.target == target for item in _waiting)
    ):
        raise ValueError(f"輸出位置已有排隊或執行中的任務：{target}")


def _enqueue(item: _QueueItem) -> None:
    global _worker
    with _QUEUE_CHANGED:
        _require_free_target_locked(item.target)
        write_job(item.job)
        if _worker is None:
            worker = threading.Thread(target=_run_queue, name="desktop-job-queue", daemon=True)
            worker.start()
            _worker = worker
        _waiting.append(item)
        _QUEUE_CHANGED.notify_all()


def create_job(request: dict) -> dict:
    kind, engine = request.get("kind"), request.get("engine")
    if kind not in ("map", "cruise", "pack", "export") or engine not in ("original", "moge3"):
        raise ValueError("任務類型或引擎錯誤")
    if kind in ("pack", "export") and engine != "original":
        raise ValueError("此交付格式只支援原始版")
    status = engine_status()[engine]
    if not status["ready"]:
        raise ValueError("此引擎尚未安裝：" + status["hint"])

    # Serialize preparations without holding the queue lock during a probe
    # or video staging. Reject busy outputs before copying any inputs.
    with _SUBMIT_LOCK:
        target = _requested_target(kind, request)
        with _QUEUE_CHANGED:
            _require_free_target_locked(target)
        # run_moge3.sh picks its own interpreters; only the original engine needs the patched pygluemap.
        engine_python = find_engine_python() if engine == "original" else None
        if engine == "original" and not engine_python:
            raise ValueError("建圖引擎沒有安裝完整：請在終端機的 mapping 資料夾重新執行 bash 安裝.sh，再重開程式")
        job_id = time.strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:6]
        directory = job_dir(job_id)
        directory.mkdir(parents=True)
        try:
            if kind == "map":
                cmd, meta = build_map_command(request, job_id)
            elif kind == "cruise":
                cmd, meta = build_cruise_command(request, job_id)
            elif kind == "export":
                cmd, meta = _build_export_command(request["map"], request.get("query_intrinsics", ""))
            else:
                cmd, meta = build_pack_command(request["map"], job_id)
            job = {"id": job_id, "kind": kind, "engine": engine, "status": "queued", "created": time.time(), **meta,
                   "engine_python": engine_python,
                   "request": {k: v for k, v in request.items() if k in (
                       "videos", "out", "name", "intrinsics", "video", "map", "route", "dense",
                       "camera_profile", "camera_confirmed", "auto_calibrate", "query_intrinsics")}}
            # Use the command's actual destination for the reservation.
            if target is not None:
                target = Path(meta["result_dir"]).resolve()
            _enqueue(_QueueItem(job.copy(), cmd, target))
        except Exception:
            shutil.rmtree(directory)
            raise
        return job


def _descendants(pid: int) -> list[int]:
    """All live PIDs in `pid`'s subtree, via /proc (children that escaped the group too)."""
    try:
        children: dict[int, list[int]] = {}
        alive: set[int] = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                parts = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                child, ppid = int(entry.name), int(parts[1])
            except (OSError, ValueError, IndexError):
                continue
            alive.add(child)
            children.setdefault(ppid, []).append(child)
    except OSError:
        return []
    found: list[int] = []
    stack = [pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if child in alive:
                found.append(child)
                stack.append(child)
    return found


def _proc_state(pid: int) -> str | None:
    """Process state from /proc, or None if reaped already (Z counts as dead)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split(maxsplit=1)[0]
    except (OSError, IndexError):
        return None


def _kill_tree(pid: int, timeout: float = 10.0) -> None:
    """SIGTERM the group, then every known descendant by PID; SIGKILL stragglers.

    The descendant list is snapshotted *before* killing: once the parent dies,
    orphans are reparented away and a ppid walk can no longer find them.
    """
    me = os.getpid()
    targets = [pid] + [p for p in _descendants(pid) if p != me]
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        pass
    for p in targets[1:]:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    while True:
        targets = [p for p in targets if _proc_state(p) not in (None, "Z", "X")]
        if not targets:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    for p in targets:
        if p != pid:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    while targets:
        targets = [p for p in targets if _proc_state(p) not in (None, "Z", "X")]
        if targets:
            time.sleep(0.1)


def _request_stop_locked(item: _QueueItem) -> None:
    if not item.job.get("stop_requested"):
        item.job["stop_requested"] = True
        _persist_status(item.job)
        _QUEUE_CHANGED.notify_all()


def stop_job(job_id: str) -> None:
    """Cancel a queued job or request asynchronous termination of a running one."""
    with _QUEUE_CHANGED:
        if _active is not None and _active.job["id"] == job_id:
            _request_stop_locked(_active)
            return
        for idx, item in enumerate(_waiting):
            if item.job["id"] == job_id:
                del _waiting[idx]
                _finish_locked(item, "stopped")
                return


def delete_job(job_id: str) -> None:
    """Delete a finished job's record, logs and staged files (not the map output).

    Only for jobs that are done/failed/stopped/interrupted: running jobs must
    be stopped first. The built map under the output dir is kept; remove it
    with a file manager if the disk space is needed.
    """
    job = read_job(job_id)
    if job.get("status") not in ("done", "failed", "stopped", "interrupted"):
        raise ValueError("執行中的任務請先按「停止」，不能直接刪除")
    shutil.rmtree(job_dir(job_id))


def stop_all() -> int:
    """Cancel all waiting jobs, then stop and reap the active subprocess."""
    with _QUEUE_CHANGED:
        count = len(_waiting)
        while _waiting:
            _finish_locked(_waiting.popleft(), "stopped")
        current = _active
        if current is not None:
            _request_stop_locked(current)
            _QUEUE_CHANGED.wait_for(lambda: _active is not current)
            count += 1
        return count


def running_count() -> int:
    with _QUEUE_CHANGED:
        return int(_active is not None)


def active_count() -> int:
    """Count queued and running jobs, including any still terminating."""
    with _QUEUE_CHANGED:
        return len(_waiting) + int(_active is not None)


# ------------------------------------------------------------------------------------------------ results
def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return ""


def map_result(job: dict) -> list[dict]:
    base = Path(job.get("result_dir", ""))
    if job["engine"] == "moge3":
        wanted = [("稀疏點雲 (原始 RGB)", "map/sparse_rgb.ply"), ("稠密點雲 (MVSFormer++)", "dense/dense.ply"),
                  ("COLMAP 地圖", "map/model"), ("獨立定位包（非場域匯入）", "localization/bundle"),
                  ("流程收據", "pipeline_receipt.json")]
    else:
        wanted = [("定位用地圖", "run/artifacts/mapping/edm/model"), ("建圖報告", "MAP_REPORT.md"),
                  ("建圖轉接包（非場域匯入）", f"{job.get('name', '')}_bundle.tar.zst"),
                  ("RGB 點雲", "run/products/map/original_rgb.ply"),
                  ("稠密點雲 (MVSFormer++)", "run/products/map/dense/dense.ply")]
    rows = []
    if job["engine"] == "original":
        archive = delivery_archive(base)
        site = delivery_site(base)
        if archive.is_file():
            rows.append(_archive_row(archive))
        elif (site / "site_profile.json").is_file():
            rows.append({"label": "搬這整個場域資料夾", "path": str(site), "size": ""})
    for label, rel in wanted:
        path = base / rel
        if path.exists():
            size = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            rows.append({"label": label, "path": str(path), "size": human(size)})
    return rows

def map_connectivity(result_dir: str | Path) -> dict | None:
    """Cross-video connectivity from map_report.json (None when not written yet).

    A map can register 226/226 images yet split into disconnected components
    (each video its own coordinate frame). The GUI must surface this before
    the operator approves the map for cruise, otherwise cross-video routes
    silently break. Pure function of the report file.
    """
    try:
        report = json.loads((Path(result_dir).expanduser() / "map_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    videos = report.get("videos", {})
    if not videos:
        return None
    return {"connected": bool(report.get("connected", True)),
            "images_registered": report.get("images_registered"),
            "images_total": report.get("images_total"),
            "components": report.get("video_components", []),
            "videos": {vid: {"source": v.get("source", vid), "keyframes": v.get("keyframes"),
                            "registered": v.get("registered")} for vid, v in videos.items()}}


def cruise_result(job: dict) -> dict | None:
    out = Path(job.get("result_dir", ""))
    summaries = sorted(out.rglob("summary.json"), key=lambda p: p.stat().st_mtime)
    if not summaries:
        return None
    folder = summaries[-1].parent
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    frame_count = summary.get("dense_frames")
    frames = folder / "frames.jsonl"
    points = []
    if frames.is_file():
        stride = max(1, ((frame_count or 0) + 1999) // 2000)
        segment = 0
        last_bucket = -1
        last_pose = None
        with frames.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if not line.strip():
                    continue
                row = json.loads(line)
                position, status = row.get("position"), row["status"]
                # Inspect even unsampled frames: a gap always splits the preview.
                if status == "NO_POSE" or position is None or not all(math.isfinite(v) for v in position):
                    segment += 1
                    continue
                last_pose = (position, status, segment)
                bucket = index // stride
                if bucket != last_bucket:
                    points.append(last_pose)
                    last_bucket = bucket
        if last_pose is not None and last_pose is not points[-1]:
            points.append(last_pose)
    return {"frames": frame_count, "coverage": summary.get("pose_coverage"),
            "status_counts": summary.get("status_counts", {}), "points": points, "dir": str(folder)}


# ------------------------------------------------------------------------------------------------ UX helpers
def ui_prefs_path() -> Path:
    return camera_profiles_dir().parent / "ui_prefs.json"


def load_ui_prefs() -> dict:
    try:
        data = json.loads(ui_prefs_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_ui_prefs(updates: dict) -> None:
    current = load_ui_prefs()
    current.update({k: v for k, v in updates.items() if v is not None})
    path = ui_prefs_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def camera_profile_summary(path: Path) -> str:
    """Friendly label for an imported camera JSON (shows resolution when valid)."""
    try:
        data = load_calibration(path)
        return f"{path.stem}（{data['image_width']}×{data['image_height']}）"
    except (OSError, ValueError):
        return path.stem


def disk_free_gib(path_raw: str) -> float | None:
    """Free disk space in GiB at the nearest existing ancestor of `path_raw`."""
    raw = (path_raw or "").strip()
    if not raw:
        return None
    try:
        cand = Path(raw).expanduser().resolve()
    except OSError:
        return None
    while not cand.exists() and cand.parent != cand:
        cand = cand.parent
    try:
        return shutil.disk_usage(cand).free / (2 ** 30)
    except OSError:
        return None


def name_normalization_warning(raw_name: str, engine: str) -> str | None:
    """Explain when an entered name will be adjusted or collapsed to a fallback folder."""
    raw = (raw_name or "").strip()
    if not raw:
        return None
    actual = _map_name(raw, engine)
    if engine == "original":
        if actual == "site" and raw.lower() != "site":
            return "原始版只支援英文與數字資料夾名稱，目前名稱會變成「site」。建議改用英文（例如 wulai_01）或按「自動命名」。"
        if actual != raw:
            return f"資料夾名稱將自動調整為「{actual}」（僅保留英文、數字、底線與連字號）。"
    elif actual != raw:
        return f"資料夾名稱將自動調整為「{actual}」。"
    return None


def _active_targets() -> set[Path]:
    with _QUEUE_CHANGED:
        targets = {item.target for item in _waiting if item.target is not None}
        if _active is not None and _active.target is not None:
            targets.add(_active.target)
    return targets


def suggest_map_name(
    out_raw: str,
    engine: str,
    videos: list[str] | None = None,
    preferred: str = "",
) -> str:
    """Pick a clean, non-colliding task name for the output directory."""
    seed = (preferred or "").strip()
    if not seed and videos:
        first = Path(videos[0]).expanduser()
        seed = first.name if first.is_dir() else first.stem
    base = _map_name(seed, engine) if seed else ""
    if not base or (base == "site" and seed.lower() != "site"):
        base = f"map_{time.strftime('%Y%m%d')}"
    elif re.search(r"_\d{1,3}$", base):
        base = re.sub(r"_\d{1,3}$", "", base) or base
    out_dir = Path(out_raw or REPO / "acam_out").expanduser()
    busy = _active_targets()

    def available(cand: str) -> bool:
        try:
            dest = (out_dir / cand).resolve()
        except OSError:
            return False
        if dest in busy:
            return False
        if map_output_status(str(out_dir), cand) is not None:
            return False
        return not dest.exists()

    if available(base):
        return base
    for index in range(2, 1000):
        cand = f"{base}_{index}"
        if available(cand):
            return cand
    return f"{base}_{int(time.time()) % 10000}"


def _probe_video_meta(path: Path) -> dict:
    size = 0
    try:
        size = path.stat().st_size
    except OSError:
        return {"name": path.name, "path": str(path), "size": 0,
                "width": None, "height": None, "duration": None, "fps": None, "unreadable": True}
    if size == 0:
        return {"name": path.name, "path": str(path), "size": 0,
                "width": None, "height": None, "duration": None, "fps": None, "unreadable": True}
    if not shutil.which("ffprobe"):
        return {"name": path.name, "path": str(path), "size": size,
                "width": None, "height": None, "duration": None, "fps": None, "unreadable": False}
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_streams", "-show_format",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=8,
        )
        if proc.returncode != 0:
            return {"name": path.name, "path": str(path), "size": size,
                    "width": None, "height": None, "duration": None, "fps": None, "unreadable": True}
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            return {"name": path.name, "path": str(path), "size": size,
                    "width": None, "height": None, "duration": None, "fps": None, "unreadable": True}
        stream = streams[0]
        width = int(stream["width"]) if stream.get("width") else None
        height = int(stream["height"]) if stream.get("height") else None
        if sideways(stream):
            width, height = height, width
        num, _, den = str(stream.get("avg_frame_rate", "0/1")).partition("/")
        fps = (float(num) / float(den)) if float(den or 0) else None
        dur_raw = (data.get("format") or {}).get("duration")
        duration = float(dur_raw) if dur_raw not in (None, "", "N/A") else None
        return {"name": path.name, "path": str(path), "size": size,
                "width": width, "height": height, "duration": duration, "fps": fps,
                "unreadable": not (width and height)}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return {"name": path.name, "path": str(path), "size": size,
                "width": None, "height": None, "duration": None, "fps": None, "unreadable": False}


def inspect_videos(entries: list[str]) -> dict:
    """Inspect added video files/folders for size, duration, resolution and readability."""
    paths = expand_videos(entries)
    items = [_probe_video_meta(path) for path in paths]
    resolutions = sorted({(item["width"], item["height"]) for item in items if item["width"] and item["height"]})
    durations = [item["duration"] for item in items if item["duration"] is not None]
    return {
        "count": len(items),
        "total_bytes": sum(item["size"] for item in items),
        "total_duration": sum(durations) if len(durations) == len(items) and items else (sum(durations) if durations else None),
        "resolutions": resolutions,
        "videos": items,
        "unreadable": [item["name"] for item in items if item["unreadable"]],
    }


def check_video_camera_compatibility(inspection: dict | None, intrinsics_path: str | None) -> list[dict]:
    """Return friendly pre-flight warnings comparing videos against the chosen camera profile."""
    if not inspection or not inspection.get("count"):
        return []
    warnings: list[dict] = []
    unreadable = inspection.get("unreadable") or []
    if unreadable:
        shown = "、".join(unreadable[:3]) + (f" 等 {len(unreadable)} 部" if len(unreadable) > 3 else "")
        warnings.append({"level": "error", "message": f"無法讀取影片：{shown}。請確認檔案完整且可正常播放。"})
    resolutions = inspection.get("resolutions") or []
    if len(resolutions) > 1:
        res_text = "、".join(f"{w}×{h}" for w, h in resolutions)
        warnings.append({"level": "warn",
                         "message": f"這批影片包含多種解析度（{res_text}），請確認為同相機同視角拍攝，否則建議分批建圖。"})
    total_dur = inspection.get("total_duration")
    if total_dur is not None and total_dur < 5.0:
        warnings.append({"level": "warn", "message": f"影片總長度只有 {total_dur:.1f} 秒，畫面可能太少，不易建成完整地圖。"})
    if intrinsics_path and intrinsics_path != "auto":
        try:
            cal = load_calibration(Path(intrinsics_path).expanduser())
            cw, ch = int(cal["image_width"]), int(cal["image_height"])
            bad = [v for v in inspection.get("videos", [])
                   if v.get("width") and v.get("height") and v["width"] * ch != v["height"] * cw]
            if bad:
                sample = "、".join(f"{v['name']}（{v['width']}×{v['height']}）" for v in bad[:2])
                if len(bad) > 2:
                    sample += f" 等 {len(bad)} 部"
                warnings.append({
                    "level": "error",
                    "message": f"畫面比例與所選相機設定（{cw}×{ch}）不符：{sample}。建圖可能會失敗，請改選對應相機設定或分批建圖。",
                })
        except (OSError, ValueError):
            pass
    return warnings


def map_quality_summary(job: dict) -> dict | None:
    """Build a plain-language health summary for a completed map job."""
    if job.get("kind") != "map" or job.get("status") != "done":
        return None
    base = Path(job.get("result_dir", "")).expanduser()
    if not base.is_dir():
        return None
    approx = uses_approximate_calibration(job)
    has_dense = (base / "dense/dense.ply").is_file() or (base / "run/products/map/dense/dense.ply").is_file()
    report_path = base / "map_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = None
        if isinstance(report, dict) and report.get("images_total"):
            reg = int(report.get("images_registered") or 0)
            total = int(report.get("images_total") or 0)
            ratio = reg / total if total else 0.0
            connected = bool(report.get("connected", True))
            comps = report.get("video_components") or []
            pts = int(report.get("points3D") or 0)
            excluded = 0
            try:
                excluded = len(json.loads((base / "acam/excluded.json").read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
            if not connected and len(comps) > 1:
                level = "bad"
                headline = f"地圖分成 {len(comps)} 個不相連區塊，不建議直接用於跨區巡航"
            elif ratio < 0.7:
                level = "warn"
                headline = f"部分畫面未對齊（{reg}/{total} 張，{ratio * 100:.0f}%），請仔細檢查 3D 預覽"
            elif report.get("export_problem"):
                level = "warn"
                headline = "這張地圖無法匯出給定位電腦：拍攝時畫面左右傾斜太多或一直朝同一方向，請保持水平重拍"
            elif approx:
                level = "warn"
                headline = "地圖已建成，但使用自動估算相機（正式巡航前請先試跑驗證）"
            else:
                level = "good"
                headline = "地圖結構完整且各影片相連，檢查 3D 預覽無誤後即可確認使用"
            parts = [f"對齊畫面 {reg}/{total} 張（{ratio * 100:.0f}%）"]
            if pts:
                parts.append(f"3D 特徵點 {pts:,} 個")
            parts.append("各影片已接通" if connected else f"分成 {len(comps)} 個區塊")
            if has_dense:
                parts.append("含精細稠密模型")
            if excluded:
                parts.append(f"自動略過 {excluded} 部不良影片")
            return {
                "level": level, "headline": headline, "detail": " · ".join(parts),
                "registered": reg, "total": total, "ratio": ratio, "points3d": pts,
                "connected": connected, "components": len(comps), "has_dense": has_dense,
                "approximate_calibration": approx,
            }
    # MoGe-3 receipt fallback
    for receipt_rel in ("pipeline_receipt.json", "map/map_receipt.json"):
        receipt_path = base / receipt_rel
        if not receipt_path.is_file():
            continue
        try:
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            level = "warn" if approx else "good"
            headline = ("地圖已建成（使用自動估算相機，正式巡航前請先用實測影片驗證）" if approx
                        else "地圖已建成，請旋轉並放大下方 3D 預覽確認場景完整")
            parts = ["MoGe-3 地圖完成"]
            if has_dense:
                parts.append("含精細稠密模型")
            if (base / "localization/bundle/run_localize.py").is_file():
                parts.append("已備妥巡航定位包")
            return {
                "level": level, "headline": headline, "detail": " · ".join(parts),
                "registered": None, "total": None, "ratio": None, "points3d": None,
                "connected": True, "components": 1, "has_dense": has_dense,
                "approximate_calibration": approx,
            }
    return None


def _last_error_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("$ ")]
    for line in reversed(lines[-40:]):
        low = line.lower()
        if any(k in low for k in ("error", "fail", "exception", "cannot", "missing", "not enough",
                                  "invalid", "oom", "killed", "無效", "失敗", "找不到", "不足")):
            return line[:180]
    return lines[-1][:180] if lines else ""


def diagnose_failure(job: dict, log_tail: str | None = None) -> dict:
    """Translate failed/stopped/interrupted job logs into plain-Chinese guidance."""
    status = job.get("status", "")
    kind = job.get("kind", "")
    exit_code = job.get("exit_code")
    error_text = job.get("error") or ""
    if log_tail is None:
        log_tail = read_log_tail(job["id"], size=60000)
    engine_tail = ""
    if kind == "map" and job.get("engine") == "original":
        engine_tail, _ = read_engine_log_tail(job, size=40000)
    combined = "\n".join(part for part in (error_text, log_tail, engine_tail) if part)
    low = combined.lower()
    snippet = _last_error_line(combined)

    if status == "stopped":
        return {
            "title": "任務已手動停止",
            "summary": "已完成的步驟會自動保留在硬碟中，之後隨時可以接著跑完。",
            "steps": ["按上方「續跑」即可從上次儲存的進度接續執行，不需要全部重來。",
                      "若不需要這筆紀錄，可按「刪除紀錄」（不會刪掉已建好的地圖檔案）。"],
            "can_resume": True, "suggest_diagnostics": False, "snippet": "",
        }
    if status == "interrupted":
        return {
            "title": "上次程式關閉時任務尚未完成",
            "summary": "系統在任務進行中關閉或重新啟動，因此將此筆紀錄標記為已中斷。",
            "steps": ["按上方「續跑」即可接續未完成的進度。",
                      "若上次是電腦休眠或當機導致中斷，建議先關閉其他大型程式再續跑。"],
            "can_resume": True, "suggest_diagnostics": False, "snippet": "",
        }

    # Failure classification
    if "cuda out of memory" in low or "cudaerrormemoryallocation" in low or "gpu out of memory" in low:
        return {
            "title": "顯示卡記憶體不足",
            "summary": "顯示卡沒有足夠的空間同時處理這批畫面（可能同時開了其他佔用顯卡的程式，或影片量較大）。",
            "steps": ["關閉其他遊戲、瀏覽器影片或 AI 程式後，按「續跑」重試。",
                      "若仍發生同樣問題，請建立新任務：減少單次建圖影片數量，或取消勾選「產生精細稠密模型」。"],
            "can_resume": True, "suggest_diagnostics": False, "snippet": snippet,
        }
    if ("not enough free disk" in low or "no space left on device" in low or "硬碟空間" in combined):
        return {
            "title": "硬碟剩餘空間不足",
            "summary": "輸出資料夾所在的磁碟空間不夠存放建圖暫存與成果檔。",
            "steps": ["清理硬碟空間（建議至少保留 20 GB 以上空位）後按「續跑」。",
                      "或改選其他剩餘空間較充足的磁碟資料夾重新建圖。"],
            "can_resume": True, "suggest_diagnostics": False, "snippet": snippet,
        }
    if ("ram available" in low or "std::bad_alloc" in low or "memoryerror" in low
            or "oom=true" in low or "out of memory" in low or exit_code in (-9, 137)):
        return {
            "title": "電腦記憶體（RAM）不足",
            "summary": "建圖需要較多系統記憶體，目前可用記憶體不足導致系統自動中止處理。",
            "steps": ["關閉瀏覽器與其他不需要的軟體後，按「續跑」從上次進度接續。",
                      "若仍不足，請將影片分成較小批次建圖（例如每次 3～5 支短片）。"],
            "can_resume": True, "suggest_diagnostics": False, "snippet": snippet,
        }
    if "aspect ratio" in low or "aspect" in low and "mismatch" in low or "比例不同" in low:
        return {
            "title": "影片畫面比例與相機設定不符",
            "summary": "所選影片的寬高比例和指定的「相機設定」不一致（可能混到不同相機或裁切模式）。",
            "steps": ["確認這批影片都是同一台相機、同一錄影模式拍攝。",
                      "回到左側「建圖」改選正確的相機設定檔，或將不同相機拍的影片分開建圖。"],
            "can_resume": False, "suggest_diagnostics": False, "snippet": snippet,
        }
    if "no video passed screening" in low or "every video looks unusable" in low:
        return {
            "title": "影片品質未通過自動篩選",
            "summary": "系統檢查後發現這批影片過於模糊、太暗／過曝、畫面缺少地景特徵（例如全拍天空或水面）或無法讀取。",
            "steps": ["先用播放器檢查影片是否畫面清晰、沒有損壞。",
                      "汰換模糊、劇烈晃動或純拍天空／水面的片段後，再重新建立任務。"],
            "can_resume": False, "suggest_diagnostics": False, "snippet": snippet,
        }
    if "camera calibration differs" in low or "invalid camera calibration" in low or "標定檔無效" in combined:
        return {
            "title": "相機設定檔不相容或格式有誤",
            "summary": "同一個輸出名稱先前已存過不同的相機設定，或是匯入的相機設定檔格式不正確。",
            "steps": ["若是換了新相機，請改用新的任務名稱重新建圖。",
                      "若檔案格式錯誤，請向工程人員索取正確的相機設定檔（.json）。"],
            "can_resume": False, "suggest_diagnostics": False, "snippet": snippet,
        }
    if kind == "map" and exit_code == 5:
        return {
            "title": "建圖完成但影片未完全接通",
            "summary": "不同支影片之間重疊畫面不足，導致地圖分成數塊。",
            "steps": ["按「開啟輸出資料夾」，在 MAP_REPORT.md 查看哪些影片沒接上。",
                      "建議補拍或挑選重疊區域更多的影片（讓前後段影片拍到相同地標），再重新建圖。"],
            "can_resume": False, "suggest_diagnostics": False, "snippet": snippet,
        }
    if "gravity axis" in low or "horizontal enough" in low:
        return {
            "title": "無法自動對齊水平方向",
            "summary": "匯出給其他電腦前系統會自動計算水平面，但這批影像的視角變化不足或雲台傾斜過大。",
            "steps": ["確認拍攝時無人機雲台保持水平，且包含多角度移動畫面。",
                      "若需協助，請按下方「複製報修資訊」交給工程人員評估。"],
            "can_resume": False, "suggest_diagnostics": False, "snippet": snippet,
        }
    if ("not ready:" in low or "unapproved location" in low or "toolkit not set up" in low
            or "mvsformer" in low or "edm_outdoor" in low or "no module named" in low
            or "command not found" in low or (exit_code == 3 and kind != "export")):
        return {
            "title": "系統環境或模型權重尚未就緒",
            "summary": "這台電腦缺少建圖所需的元件、顯示卡驅動或模型權重檔。",
            "steps": ["關閉程式，在終端機的 mapping 資料夾重新執行 bash 安裝.sh，完成後再開啟程式。",
                      "仍然失敗時，按右上角「系統檢查」→「複製完整診斷報告」，連同下方「複製報修資訊」求助。"],
            "can_resume": False, "suggest_diagnostics": True, "snippet": snippet,
        }
    return {
        "title": "任務執行時發生錯誤",
        "summary": "處理過程遇到未預期的問題而中止，您可以先嘗試續跑，或將報修資訊交給工程人員。",
        "steps": ["按上方「續跑」再試一次（已完成的進度不會重算）。",
                  "若重試仍失敗，請按「複製報修資訊」貼給工程人員協助排查。"],
        "can_resume": True, "suggest_diagnostics": True, "snippet": snippet,
    }


def resume_plan_friendly(job: dict) -> list[tuple[str, str]]:
    """Human-friendly view of `resume_plan` without changing the tested `resume_plan` keys."""
    labels = {
        "前處理 keyframes": "擷取關鍵畫面",
        "雙視角幾何快取": "畫面配對紀錄",
        "特徵/配對快取": "影像特徵快取",
        "SIFT 資料庫": "特徵索引資料",
        "GlueMap 匹配＋BA": "3D 地圖運算",
        "稠密點雲": "精細稠密模型",
        "巡航定位": "巡航定位",
    }
    marks = {"skip": "已完成（直接跳過）", "reuse": "已有紀錄（可沿用）", "redo": "將重新計算"}
    return [(labels.get(stage, stage), marks.get(action, action)) for stage, action in resume_plan(job)]


def build_support_report(job: dict) -> str:
    """One-click support summary a non-engineer can copy and send to IT/engineers."""
    diag = diagnose_failure(job)
    log_tail = read_log_tail(job["id"], size=12000)
    tail_lines = log_tail.splitlines()[-60:]
    lines = [
        "=== 無人機地圖工作台 · 問題回報資訊 ===",
        f"任務名稱：{job.get('name', '')}",
        f"任務類型：{job.get('kind', '')} · 處理引擎：{job.get('engine', '')}",
        f"目前狀態：{job.get('status', '')}" + (f"（結束碼 {job.get('exit_code')}）" if job.get("exit_code") is not None else ""),
        f"輸出位置：{job.get('result_dir', '')}",
        f"系統判斷：{diag['title']} — {diag['summary']}",
    ]
    if job.get("error"):
        lines.append(f"錯誤摘要：{job['error']}")
    lines.append("")
    lines.append("--- 最近執行日誌（最後 60 行）---")
    lines.extend(tail_lines or ["（無日誌內容）"])
    return "\n".join(lines)


def is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def windows_folders() -> list[Path]:
    """The Windows folders a WSL user keeps videos and ZIPs in (drag and drop does not cross into WSLg)."""
    # os.path.isdir: Windows refuses to list some profiles, and Path.is_dir would raise.
    return [profile / name for name in ("Downloads", "Desktop", "Videos")
            for profile in Path("/mnt/c/Users").glob("*")
            if profile.name not in ("Public", "Default", "Default User", "All Users") and os.path.isdir(profile / name)]


def wsl_open_command(path: Path) -> list[str] | None:
    """On WSL2, build a Windows Explorer / default-app command so folders open natively in Windows."""
    if not is_wsl() or not shutil.which("wslpath") or not shutil.which("explorer.exe"):
        return None
    try:
        resolved = path.resolve()
        proc = subprocess.run(["wslpath", "-w", str(resolved)], capture_output=True, text=True, timeout=5)
        win_path = proc.stdout.strip()
        if proc.returncode != 0 or not win_path:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    if resolved.is_dir():
        return ["explorer.exe", win_path]
    if shutil.which("cmd.exe"):
        return ["cmd.exe", "/c", "start", "", win_path]
    return ["explorer.exe", f"/select,{win_path}"]
