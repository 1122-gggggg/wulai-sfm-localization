"""Inventory the input videos and check them against the calibration's aspect ratio."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


@dataclass(frozen=True)
class Video:
    path: Path
    width: int
    height: int
    fps: float
    frames: int
    duration: float


def find_videos(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)


def sideways(stream: dict) -> bool:
    """A phone held upright stores lying frames plus a rotation, which OpenCV and the engine apply."""
    turns = [data.get("rotation") for data in stream.get("side_data_list") or []]
    turns.append((stream.get("tags") or {}).get("rotate"))
    return any(turn is not None and round(float(turn)) % 180 for turn in turns)


def probe(path: Path) -> Video:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_streams", "-show_format",  # asking for side_data entries alone dumps every frame on FFmpeg 4.4
            "-of", "json", str(path),
        ],
        text=True,
    )
    data = json.loads(raw)
    stream = data["streams"][0]
    num, _, den = str(stream.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    frames = int(stream.get("nb_frames") or round(fps * duration))
    width, height = int(stream["width"]), int(stream["height"])
    if sideways(stream):
        width, height = height, width
    return Video(path, width, height, fps, frames, duration)


def aspect_mismatches(videos: list[Video], calibration: dict) -> list[Video]:
    """Videos whose aspect ratio differs from the calibration (K can only be rescaled, not re-cropped)."""

    cw, ch = int(calibration["image_width"]), int(calibration["image_height"])
    return [v for v in videos if v.width * ch != v.height * cw]
