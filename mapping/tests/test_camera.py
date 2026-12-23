"""Chessboard calibration and undistortion against a rendered camera with known lens distortion."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acam import camera  # noqa: E402
from acam.calibration import load_calibration  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
SIZE = (960, 540)
K = np.array([[700.0, 0, 490], [0, 705.0, 262], [0, 0, 1]])
DIST = np.array([-0.22, 0.06, 0.001, -0.0015, 0.0])


def _rays() -> np.ndarray:
    grid = np.stack(np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1])), -1).reshape(-1, 1, 2).astype(np.float64)
    return cv2.undistortPoints(grid, K, DIST).reshape(-1, 2)


def _board_frame(rays: np.ndarray, offset, tilt) -> np.ndarray:
    """10x7 squares of side 1 with a white margin, seen through the distorted lens."""
    rotation = cv2.Rodrigues(np.array(tilt, float))[0]
    centre = np.array([*offset, 14.0])
    directions = np.column_stack([rays, np.ones(len(rays))])
    depth = (rotation[:, 2] @ centre) / (directions @ rotation[:, 2])
    x, y = ((directions * depth[:, None] - centre) @ rotation[:, :2] + [5.0, 3.5]).T
    inside = (x > 0) & (x < 10) & (y > 0) & (y < 7)
    black = inside & ((np.floor(x) + np.floor(y)) % 2 == 0)
    margin = (x > -1) & (x < 11) & (y > -1) & (y < 8)
    gray = np.where(black, 20, np.where(margin, 235, 120)).astype(np.uint8).reshape(SIZE[1], SIZE[0])
    return cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def _write(path: Path, frames: list, fps: int = 5) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture(scope="module")
def board_video(tmp_path_factory) -> Path:
    rays = _rays()
    frames = [_board_frame(rays, (dx, dy), (tx, ty, 0.05))
              for dx in (-4.2, -1.4, 1.4, 4.0) for dy, tx, ty in ((-1.3, 0.4, -0.3), (0.0, -0.35, 0.35), (1.3, 0.1, 0.4))]
    frames += [_board_frame(rays, (x, y), (0.3, 0.3 if x < 0 else -0.3, 0.0)) for x in (-2.8, 2.8) for y in (-1.0, 1.0)]
    return _write(tmp_path_factory.mktemp("board") / "board.mp4", frames)


def test_calibration_recovers_the_lens_and_feeds_the_mapper(board_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "camera.json"
    assert camera.main(["calibrate", str(board_video), "--out", str(out)]) == 0
    profile = load_calibration(out)
    lens = np.array(profile["raw_lens"]["K"])
    assert np.allclose([lens[0, 0], lens[1, 1]], [700, 705], rtol=0.02)
    assert np.allclose(lens[:2, 2], [490, 262], atol=12)

    # A straight wall edge bows through the lens and must come out straight again.
    rays = _rays()
    edge = np.where(rays[:, 1] > 0.28, 230, 30).astype(np.uint8).reshape(SIZE[1], SIZE[0])
    source = _write(tmp_path / "wall.mp4", [cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)] * 5)
    assert camera.main(["undistort", str(source), "--profile", str(out), "--out", str(tmp_path / "flat.mp4")]) == 0

    def bow(path: Path) -> float:
        ok, frame = cv2.VideoCapture(str(path)).read()
        assert ok
        rows = (frame[:, 20:-20, 0] < 128).sum(axis=0).astype(float)
        columns = np.arange(len(rows))
        return float(np.abs(rows - np.polyval(np.polyfit(columns, rows, 1), columns)).max())

    assert bow(source) > 5
    assert bow(tmp_path / "flat.mp4") < 1.5


def test_footage_without_a_board_says_what_to_film(tmp_path: Path, capsys) -> None:
    video = _write(tmp_path / "plain.mp4", [np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)] * 10)
    assert camera.main(["calibrate", str(video), "--out", str(tmp_path / "x.json")]) == 2
    assert "棋盤格" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_profile_refuses_footage_of_another_shape(board_video: Path, tmp_path: Path, capsys) -> None:
    profile = {"image_width": 1000, "image_height": 1000, "K": np.eye(3).tolist(),
               "raw_lens": {"K": np.eye(3).tolist(), "distortion": [0] * 5}}
    path = tmp_path / "square.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    assert camera.main(["undistort", str(board_video), "--profile", str(path), "--out", str(tmp_path / "o.mp4")]) == 2
    assert "比例不同" in capsys.readouterr().err


def test_undistorted_copy_is_not_reused_for_another_camera_or_video(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from acam import cli

    made = []

    def undistort(command, **_kwargs):
        made.append(command)
        Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[-1]).touch()
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", undistort)
    monkeypatch.setattr(cli.runner, "engine_env", lambda _paths: {})
    video, profile = tmp_path / "a.mp4", tmp_path / "camera.json"
    video.write_bytes(b"one")
    profile.write_text("A")

    def run() -> Path:
        return cli.undistorted_copy(SimpleNamespace(python="py"), video, profile, tmp_path / "out")

    first = run()
    assert run() == first and len(made) == 1 and first.name == "a.mp4"
    profile.write_text("B")
    second = run()
    video.write_bytes(b"another")
    assert len({first, second, run()}) == 3 and len(made) == 3


@pytest.mark.parametrize(("size", "expected"), [((3840, 2160), (1920, 1080)), ((4000, 3000), (1920, 1440)),
                                               ((2704, 1520), (1690, 950)), ((1080, 1920), (1080, 1920))])
def test_large_footage_shrinks_without_changing_shape(size, expected) -> None:
    assert camera._output_size(*size) == expected
    assert size[0] * expected[1] == size[1] * expected[0]


def test_resume_after_a_stop_during_preprocessing_starts_that_stage_over(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from acam import runner

    job = SimpleNamespace(run=tmp_path / "run", workspace=tmp_path / "workspace", meta=tmp_path / "acam")
    (job.run / "inputs").mkdir(parents=True)  # what a stopped first attempt leaves behind

    def engine(*_args, **_kwargs):
        job.run.mkdir()  # the engine insists on creating this folder itself
        (job.run / "receipts").mkdir()
        (job.run / "receipts/direct_preprocessing.json").write_text('{"keyframes": 7}')
        return 0, "", {}

    monkeypatch.setattr(runner, "render_gluemap_config", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "map_argv", lambda *_, **__: [])
    monkeypatch.setattr(runner, "engine_env", lambda _paths: {})
    monkeypatch.setattr(runner, "run_logged", engine)
    assert runner.preprocess(None, job, 256) == 7
