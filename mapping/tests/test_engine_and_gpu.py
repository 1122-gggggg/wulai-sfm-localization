"""Engine-install probe, GPU probes, and the GPU-OOM wait-and-resume path of run_map."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from acam import engine_check, hw, plan, runner

# PyTorch's message from the real shared-GPU failure (job "tertr", 2026-11-18), shortened.
REAL_OOM = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.05 GiB. GPU 0 has a total capacity "
            "of 31.35 GiB of which 2.77 GiB is free. Process 3754654 has 668.00 MiB memory in use. Process 2437000 "
            "has 15.57 GiB memory in use. Including non-PyTorch memory, this process has 11.98 GiB memory in use.")


def _line(**facts) -> str:
    return "noise\nACAM_PROBE " + json.dumps(facts) + "\n"


GOOD = dict(torch="2.7.1", cuda=True, pycolmap="4.0.4", pygluemap=True, patched=True, abi=True)


def test_probe_accepts_a_patched_abi_compatible_build() -> None:
    status = engine_check.parse(_line(**GOOD))
    assert status.ok and "pycolmap 4.0.4" in status.summary()


def test_probe_rejects_unpatched_pygluemap() -> None:
    status = engine_check.parse(_line(**{**GOOD, "patched": False}))
    assert not status.ok and "unpatched" in status.problems[0]


def test_probe_rejects_pybind_abi_mismatch() -> None:
    status = engine_check.parse(_line(**{**GOOD, "abi": False, "abi_error": "ReprojErrorCost(): incompatible"}))
    assert not status.ok and "pybind11" in status.problems[0] and "incompatible" in status.problems[0]


def test_probe_reports_import_errors_and_missing_cuda() -> None:
    status = engine_check.parse(_line(torch="2.7.1", cuda=False, error="ModuleNotFoundError: No module named 'pyceres'"))
    assert len(status.problems) == 2 and "pyceres" in status.problems[0]


def test_probe_handles_a_crashed_interpreter() -> None:
    status = engine_check.parse("", "Segmentation fault", -11)
    assert not status.ok and "Segmentation fault" in status.problems[0]


def test_probe_runs_a_real_interpreter() -> None:
    status = engine_check.probe(sys.executable)  # the test interpreter has no engine: a clean "not ok"
    assert isinstance(status.ok, bool) and (status.ok or status.problems)


def test_gpu_probe_parsing() -> None:
    assert hw.gpu_free_mib([["2836"]]) == 2836
    assert hw.gpu_free_mib([]) is None and hw.gpu_free_mib([["n/a"]]) is None
    procs = hw.gpu_processes([["3754654", "/usr/bin/Xorg", "668"], ["2437000", "/opt/x/python", "15944"], ["bad"]])
    assert procs == [(2437000, "python", 15944), (3754654, "Xorg", 668)]
    assert hw.format_gpu_processes(procs, limit=1) == "python (pid 2437000, 15944 MiB)"


def test_cuda_oom_need_comes_from_the_last_message() -> None:
    assert plan.cuda_oom_need_mib(REAL_OOM, margin_mib=0) == int(11.98 * 1024 + 3.05 * 1024)
    assert plan.cuda_oom_need_mib("CUDA out of memory.") is None


def test_wait_for_vram_returns_once_memory_frees() -> None:
    readings, slept = iter([1000, 5000, 20000]), []
    freed, free = runner.wait_for_vram(16000, timeout=999, poll=1, free_fn=lambda: next(readings),
                                       sleep=slept.append, clock=lambda: 0.0)
    assert (freed, free) == (True, 20000) and len(slept) == 2


def test_wait_for_vram_times_out_and_tolerates_no_gpu() -> None:
    clock = iter([0.0, 5.0, 11.0])
    assert runner.wait_for_vram(16000, timeout=10, poll=1, free_fn=lambda: 100, sleep=lambda s: None,
                                clock=lambda: next(clock)) == (False, 100)
    assert runner.wait_for_vram(16000, free_fn=lambda: None) == (True, None)


def test_engine_env_enables_expandable_segments(monkeypatch) -> None:
    from acam.config import load_paths

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert runner.engine_env(load_paths())["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")  # an explicit choice wins
    assert runner.engine_env(load_paths())["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def _job(tmp_path: Path) -> runner.MapJob:
    return runner.MapJob(site="s", corpus=tmp_path / "c", run=tmp_path / "run", workspace=tmp_path / "w",
                         meta=tmp_path / "meta", intrinsics=tmp_path / "k.json")


def _fake_engine(monkeypatch, tmp_path: Path, outcomes: list[tuple[int, str]]) -> list[str]:
    """run_logged returns `outcomes` in order; rc 0 writes the final receipt."""

    from acam.config import load_paths

    calls: list[str] = []

    def fake_run_logged(argv, **kw):
        rc, text = outcomes[len(calls)]
        calls.append(kw["label"])
        if rc == 0:
            receipt = tmp_path / "run/products/FINAL_RECEIPT.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps({"artifact_type": "ADOPTED_MAPPING_FINAL_RECEIPT"}))
        return rc, text, {"peak_gib": 1.0, "oom_kills": 0}

    monkeypatch.setattr(runner, "run_logged", fake_run_logged)
    monkeypatch.setattr(runner, "scope_available", lambda: False)
    monkeypatch.setattr(runner, "gpu_processes", lambda: [(2437000, "python", 15944)])
    return calls, load_paths()


def test_gpu_oom_waits_for_vram_then_resumes_at_the_same_setting(tmp_path, monkeypatch, capsys) -> None:
    calls, paths = _fake_engine(monkeypatch, tmp_path, [(1, REAL_OOM), (0, "done")])
    monkeypatch.setattr(runner, "gpu", lambda: {"memory_total_mib": 32607})
    waited: list[int] = []
    monkeypatch.setattr(runner, "wait_for_vram", lambda need: waited.append(need) or (True, 30000))
    result = runner.run_map(paths, _job(tmp_path), tracks=1024)
    assert calls == ["map1", "map2"] and waited == [plan.cuda_oom_need_mib(REAL_OOM)]
    assert [a["num_track_per_img"] for a in result["attempts"]] == [1024, 1024]
    assert result["attempts"][0]["gpu_oom"] is True
    assert "python (pid 2437000" in capsys.readouterr().out


def test_gpu_oom_gives_up_when_vram_never_frees(tmp_path, monkeypatch) -> None:
    calls, paths = _fake_engine(monkeypatch, tmp_path, [(1, REAL_OOM)])
    monkeypatch.setattr(runner, "gpu", lambda: {"memory_total_mib": 32607})
    monkeypatch.setattr(runner, "wait_for_vram", lambda need: (False, 2836))
    with pytest.raises(RuntimeError, match=r"still not free.*python \(pid 2437000"):
        runner.run_map(paths, _job(tmp_path), tracks=1024)
    assert calls == ["map1"]


def test_gpu_oom_fails_fast_when_the_gpu_is_too_small(tmp_path, monkeypatch) -> None:
    calls, paths = _fake_engine(monkeypatch, tmp_path, [(1, REAL_OOM)])
    monkeypatch.setattr(runner, "gpu", lambda: {"memory_total_mib": 12288})
    monkeypatch.setattr(runner, "wait_for_vram", lambda need: pytest.fail("must not wait"))
    with pytest.raises(RuntimeError, match="GPU has 12288 MiB"):
        runner.run_map(paths, _job(tmp_path), tracks=1024)


def test_gpu_oom_on_the_last_attempt_is_final(tmp_path, monkeypatch) -> None:
    calls, paths = _fake_engine(monkeypatch, tmp_path, [(1, REAL_OOM)])
    with pytest.raises(RuntimeError, match="after 1 attempt"):
        runner.run_map(paths, _job(tmp_path), tracks=1024, max_attempts=1)


def test_run_logged_reports_only_this_attempts_output(tmp_path) -> None:
    log = tmp_path / "mapping.log"
    log.write_text("attempt 1: " + REAL_OOM + "\n")
    rc, text, _ = runner.run_logged([sys.executable, "-c", "print('attempt 2: segfault-ish failure'); raise SystemExit(3)"],
                                    env={"PATH": "/usr/bin:/bin"}, log=log, trace=tmp_path / "mem.csv", label="map2",
                                    use_scope=False, mem_max=0, swap_max=0)
    assert rc == 3 and "attempt 2" in text and not plan.is_cuda_oom(text)
    assert "attempt 1" in log.read_text()  # the log itself keeps every attempt


def test_probe_rejects_an_env_that_cannot_load_the_retrieval_model() -> None:
    status = engine_check.parse(_line(**GOOD, retrieval=False,
                                      retrieval_error="ModuleNotFoundError: No module named 'pytorch_lightning'"))
    assert not status.ok and "pytorch_lightning" in status.problems[0] and "pytorch-lightning==2.6.1" in status.problems[0]
    assert engine_check.parse(_line(**GOOD, retrieval=True)).ok


def test_probe_lists_missing_runtime_modules() -> None:
    status = engine_check.parse(_line(**GOOD, missing=["kornia.utils.grid (ModuleNotFoundError)"]))
    assert not status.ok and "kornia.utils.grid" in status.problems[0] and "kornia==0.8.2" in status.problems[0]
    assert "kornia.utils.grid" in engine_check.PROBE  # the module list is baked into the probe source
