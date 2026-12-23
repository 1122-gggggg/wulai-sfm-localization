"""Can this interpreter run the mapping engine? One probe shared by `doctor` and the GUI.

Importing `pygluemap` is not enough. Two broken installs import cleanly and only fail
minutes into a run, at bundle adjustment:

* a `pygluemap` built from an unpatched GlueMap checkout lacks `set_pose_manifold`;
* a `pygluemap` built with pip's default build isolation picks up the newest pybind11,
  whose internals ABI differs from the one pycolmap/pyceres wheels were built with, so
  pycolmap objects are rejected with "incompatible function arguments".
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field

#: Modules the engine imports lazily, deep inside a run (minutes in). `kornia.utils.grid`
#: exists in the pinned kornia 0.8.2 but not in 0.8.3, where VGGSfM track refinement fails.
RUNTIME_MODULES = ("kornia.utils.grid", "faiss", "h5py", "hydra", "omegaconf", "lightglue", "plyfile",
                   "pytorch_lightning", "pytorch_metric_learning", "yacs", "loguru", "timm", "einops")

PROBE = r"""
import importlib, json
out = {}
missing = []
for name in %r:
    try:
        importlib.import_module(name)
    except Exception as error:
        missing.append(f"{name} ({type(error).__name__})")
out["missing"] = missing
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    import pycolmap
    out["pycolmap"] = pycolmap.__version__
    import numpy as np
    import pygluemap, gluemap
    out["pygluemap"] = True
    out["patched"] = hasattr(pygluemap, "set_pose_manifold")
    try:
        pygluemap.ReprojErrorCost(pycolmap.CameraModelId.PINHOLE, np.zeros(2))
        out["abi"] = True
    except TypeError as error:
        out["abi"] = False
        out["abi_error"] = str(error).splitlines()[0]
    try:  # GlueMap's SALAD retrieval model: pulls pytorch_lightning / pytorch_metric_learning
        from gluemap.utils.model_loader import _import_vpr_model
    except ImportError:
        _import_vpr_model = None
    if _import_vpr_model is not None:
        try:
            _import_vpr_model()
            out["retrieval"] = True
        except Exception as error:
            out["retrieval"] = False
            out["retrieval_error"] = f"{type(error).__name__}: {error}"
except Exception as error:
    out["error"] = f"{type(error).__name__}: {error}"
print("ACAM_PROBE " + json.dumps(out))
""" % (RUNTIME_MODULES,)

FIX_BUILD = ("rebuild it with `./scripts/setup.sh --build --no-checkpoints` "
             "(patched source, no build isolation, pybind11 matching pycolmap)")


@dataclass(frozen=True)
class EngineStatus:
    facts: dict
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        f = self.facts
        if "torch" not in f:
            return f.get("error", "probe produced no output")
        return f"torch {f['torch']} cuda={f.get('cuda')} pycolmap {f.get('pycolmap', '?')}"


def parse(stdout: str, stderr: str = "", returncode: int = 0) -> EngineStatus:
    """Turn the probe's output into facts plus a list of plain-language problems."""

    line = next((ln for ln in stdout.splitlines() if ln.startswith("ACAM_PROBE ")), None)
    if line is None:
        tail = (stderr.strip() or stdout.strip())[-300:]
        return EngineStatus({"error": tail or f"exit code {returncode}"}, [f"engine python did not run: {tail}"])
    facts = json.loads(line[len("ACAM_PROBE "):])
    problems: list[str] = []
    if "error" in facts:
        problems.append(f"engine import failed: {facts['error']}")
    if "torch" in facts and not facts.get("cuda"):
        problems.append("torch cannot see a CUDA GPU")
    if facts.get("pygluemap"):
        if not facts.get("patched"):
            problems.append(f"pygluemap was built from an unpatched GlueMap (no set_pose_manifold); {FIX_BUILD}")
        if not facts.get("abi"):
            problems.append("pygluemap and pycolmap use different pybind11 ABIs "
                            f"({facts.get('abi_error', 'type mismatch')}); {FIX_BUILD}")
    if facts.get("missing"):
        problems.append(f"engine modules missing or incompatible: {', '.join(facts['missing'])}; "
                        "install the pins in environment/engine.requirements.txt (e.g. kornia==0.8.2)")
    if facts.get("retrieval") is False:
        problems.append(f"GlueMap's retrieval model (SALAD) cannot load: {facts.get('retrieval_error', '?')}; "
                        "install `pytorch-lightning==2.6.1 pytorch-metric-learning==2.9.0` into the engine env")
    return EngineStatus(facts, problems)


def probe(python: str, env: dict[str, str] | None = None, timeout: float = 180) -> EngineStatus:
    try:
        result = subprocess.run([python, "-c", PROBE], capture_output=True, text=True, env=env, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        return EngineStatus({"error": str(error)}, [f"engine python did not run: {error}"])
    return parse(result.stdout, result.stderr, result.returncode)


def main(argv: list[str] | None = None) -> int:
    """`python -m acam.engine_check [python]`: probe an interpreter (default: this one)."""

    args = sys.argv[1:] if argv is None else argv
    status = probe(args[0] if args else sys.executable)
    print(f"engine: {status.summary()}")
    for problem in status.problems:
        print(f"  FAIL {problem}")
    print("ok" if status.ok else "not ok")
    return 0 if status.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
