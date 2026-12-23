"""Camera calibration from a chessboard video, and undistortion of the footage it applies to.

The engine only accepts undistorted PINHOLE footage. A profile made here therefore holds the
pinhole K of the *undistorted* image plus `raw_lens`, the measured lens; `acam map` uses the
latter to undistort the videos before anything else reads them.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

BOARD = (9, 6)            # inner corners of docs/chessboard_9x6.svg
MIN_VIEWS, MAX_VIEWS = 12, 40
MAX_RMS_PX = 1.0          # at 1280 px image width
MAX_SIDE_PX = 1920        # undistorted copies; 4K adds hours, not accuracy: the matcher works far below this
MIN_COVERAGE = 0.6        # share of an 8x8 image grid that must have seen a corner


def _board_views(video: Path) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Chessboard corners from clearly different board positions, and the frame size."""
    capture = cv2.VideoCapture(str(video))
    step = max(1, round((capture.get(cv2.CAP_PROP_FPS) or 30) / 5))
    views: list[np.ndarray] = []
    size, index = None, -1
    while len(views) < MAX_VIEWS and capture.grab():
        index += 1
        if index % step:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[1], gray.shape[0]
        scale = min(1.0, 1280 / size[0])
        found, corners = cv2.findChessboardCorners(
            cv2.resize(gray, None, fx=scale, fy=scale), BOARD,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        if not found:
            continue
        window = max(5, round(5 / scale))
        corners = cv2.cornerSubPix(gray, (corners / scale).astype(np.float32), (window, window), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        if all(np.abs(corners - seen).mean() > 0.03 * size[0] for seen in views):
            views.append(corners)
    capture.release()
    if size is None:
        raise ValueError("無法讀取影片")
    return views, size


def calibrate(video: Path) -> dict:
    """Measure one lens and recording mode; raises ValueError with what to film differently."""
    views, (width, height) = _board_views(video)
    if len(views) < MIN_VIEWS:
        raise ValueError(f"只找到 {len(views)} 個不同位置的棋盤格（至少要 {MIN_VIEWS} 個）。"
                         "請讓整張棋盤格都在畫面內，慢慢移到各個角落並傾斜，再拍一次")
    cells = {(int(x * 8 / width), int(y * 8 / height)) for view in views for x, y in view.reshape(-1, 2)}
    if len(cells) < MIN_COVERAGE * 64:
        raise ValueError(f"棋盤格只掃過畫面的 {len(cells) / 64:.0%}（至少要 {MIN_COVERAGE:.0%}）。"
                         "請讓棋盤格也出現在畫面四個角落與邊緣，再拍一次")
    board = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2)
    rms, K, dist, _, _ = cv2.calibrateCamera([board] * len(views), views, (width, height), None, None)
    if rms * 1280 / width > MAX_RMS_PX:
        raise ValueError(f"校正誤差太大（{rms:.2f} 像素）。請固定焦距與變焦、關閉防手震，"
                         "棋盤格要平整，並放慢移動速度，再拍一次")
    pinhole, _ = cv2.getOptimalNewCameraMatrix(K, dist, (width, height), 0)
    return {
        "schema_version": 1, "image_width": width, "image_height": height,
        "K": [[float(pinhole[0, 0]), 0.0, float(pinhole[0, 2])], [0.0, float(pinhole[1, 1]), float(pinhole[1, 2])],
              [0, 0, 1]],
        "images_are_undistorted": True,
        "raw_lens": {"K": K.tolist(), "distortion": dist.ravel().tolist()},
        "calibration": {"views": len(views), "rms_px": float(rms), "coverage": len(cells) / 64},
    }


def _output_size(width: int, height: int) -> tuple[int, int]:
    """At most MAX_SIDE_PX with exactly the same shape (the engine compares aspect ratios exactly) and even sides."""
    if max(width, height) <= MAX_SIDE_PX:
        return width, height
    unit = math.gcd(width, height)
    shape = width // unit, height // unit
    for multiple in range(MAX_SIDE_PX // max(shape), 0, -1):
        if not (shape[0] * multiple % 2 or shape[1] * multiple % 2):
            return shape[0] * multiple, shape[1] * multiple
    return width, height


def undistort(video: Path, profile: dict, out: Path) -> None:
    """Re-render `video` as the profile's pinhole camera sees it (same frame rate, no audio)."""
    capture = cv2.VideoCapture(str(video))
    width, height = (int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or width <= 0:
        raise ValueError(f"無法讀取影片 {video.name}")
    if width * profile["image_height"] != height * profile["image_width"]:
        raise ValueError(f"{video.name} 是 {width}x{height}，與相機設定 "
                         f"{profile['image_width']}x{profile['image_height']} 的比例不同")
    size = _output_size(width, height)
    source, target = (np.diag([side / profile["image_width"], side / profile["image_width"], 1.0])
                      for side in (width, size[0]))
    lens = profile["raw_lens"]
    maps = cv2.initUndistortRectifyMap(source @ np.array(lens["K"]), np.array(lens["distortion"]), None,
                                       target @ np.array(profile["K"], dtype=float), size, cv2.CV_16SC2)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f"{out.stem}.part.mp4")
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(capture.get(cv2.CAP_PROP_FPS) or 30), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "14", "-pix_fmt", "yuv420p", str(partial)], stdin=subprocess.PIPE)
    assert encoder.stdin is not None
    total, done = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))), 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        encoder.stdin.write(cv2.remap(frame, *maps, cv2.INTER_LINEAR).tobytes())
        done += 1
        if done * 10 // total != (done - 1) * 10 // total:
            print(f"        {min(100, done * 100 // total)}%", flush=True)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise ValueError(f"{video.name} 去畸變失敗（ffmpeg）")
    partial.replace(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="acam.camera", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate", help="chessboard video -> camera profile JSON")
    c.add_argument("video", type=Path)
    c.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("undistort", help="video -> undistorted video")
    u.add_argument("video", type=Path)
    u.add_argument("--profile", type=Path, required=True)
    u.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "calibrate":
            profile = calibrate(args.video)
            args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(profile["calibration"]))
        else:
            undistort(args.video, json.loads(args.profile.read_text(encoding="utf-8")), args.out)
            print(args.out)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
