#!/usr/bin/env bash
# Fetch and pin the third-party engine pieces. Idempotent.
#   scripts/setup.sh [--build] [--no-checkpoints]      (安裝.sh runs this inside the engine environment)
#   --build            also `pip install -e third_party/gluemap` (needs Ceres/Eigen/METIS/Boost, see README)
#   --no-checkpoints   skip the ~8 GB of downloads
# MVSFormer++ weights (optional, dense cloud only) are NOT downloaded: model_best.pth + config.json at third_party/mvsformerpp/weights/ (or set ACAM_MVS_CHECKPOINT/ACAM_MVS_CONFIG).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$HERE/third_party"
PY="${ACAM_PYTHON:-$TP/envs/engine/bin/python}"
[ -n "${ACAM_PYTHON:-}" ] || [ -x "$PY" ] || PY=python3
CK="$HERE/configs/checkpoints.validated.json"
BUILD=0; DOWNLOAD=1
for arg in "$@"; do
  case "$arg" in --build) BUILD=1 ;; --no-checkpoints) DOWNLOAD=0 ;; *) echo "unknown option $arg" >&2; exit 2 ;; esac
done
pin() { "$PY" - "$CK" "$1" <<'E'
import json,sys
d=json.load(open(sys.argv[1]))["sources"]; k=sys.argv[2]
print({"gluemap":d["gluemap"]["commit"],"edm":d["edm"]["commit"],"megaloc":"5fe0dd697c4a70ba3e23607f6716ab3c606b16db"}[k])
E
}
sha() { "$PY" - "$CK" "$1" <<'E'
import json,sys
d=json.load(open(sys.argv[1]))["sources"]; k=sys.argv[2]
print(d["gluemap"]["checkpoints"].get(k) or (d["edm"]["sha256"] if k=="edm" else d["megaloc"]["sha256"]))
E
}
verify() { # file key
  local got; got="$(sha256sum "$1" | cut -d' ' -f1)"
  [ "$got" = "$(sha "$2")" ] || { echo "SHA256 mismatch for $1 (got $got)" >&2; return 1; }
}
fetch() { # url file key: resumable; the final name only ever holds a verified file
  if [ -f "$2" ] && verify "$2" "$3" 2>/dev/null; then echo "  already have $(basename "$2")"; return; fi
  mkdir -p "$(dirname "$2")"
  if ! { [ -f "$2.part" ] && verify "$2.part" "$3" 2>/dev/null; }; then
    echo "  downloading $(basename "$2")"
    # Not curl --retry: it discards what the stalled attempt had already received.
    local attempt done=0
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
      if curl -fL --connect-timeout 30 --speed-limit 1000 --speed-time 60 -C - -o "$2.part" "$1"; then done=1; break; fi
      sleep 3
    done
    [ "$done" = 1 ] || { echo "download not finished, run this again to continue it" >&2; return 1; }
    verify "$2.part" "$3" || { rm -f "$2.part"; echo "corrupt download, run this again" >&2; return 1; }
  fi
  mv "$2.part" "$2"
}
clone_pinned() { # url dir commit
  if [ ! -d "$2/.git" ]; then  # an interrupted clone or checkout must not look like a finished one
    rm -rf "$2.tmp"
    git clone "$1" "$2.tmp"
    git -C "$2.tmp" checkout --quiet "$3"
    git -C "$2.tmp" submodule update --init --recursive
    mv "$2.tmp" "$2"
  fi
  if [ "$(git -C "$2" rev-parse HEAD)" = "$3" ]; then return; fi
  git -C "$2" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "$2" checkout --quiet "$3"
}
apply_patch() { # dir patch
  if git -C "$1" apply --reverse --check "$2" >/dev/null 2>&1; then echo "  patch already applied: $(basename "$2")"
  else git -C "$1" apply "$2" && echo "  applied $(basename "$2")"; fi
}

mkdir -p "$TP"
echo "[1/4] GlueMap (colmap/gluemap @ $(pin gluemap | cut -c1-9)) + local patches"
clone_pinned https://github.com/colmap/gluemap "$TP/gluemap" "$(pin gluemap)"
git -C "$TP/gluemap" submodule update --init --recursive
apply_patch "$TP/gluemap" "$HERE/patches/gluemap.patch"
# DG++ ships as a nested submodule: its weights_only fix lives in its own patch.
apply_patch "$TP/gluemap/thirdparty/doppelgangers-plusplus" "$HERE/patches/doppelgangers-weights-only.patch"
echo "[2/4] EDM (chicleee/EDM @ $(pin edm | cut -c1-9))"
clone_pinned https://github.com/chicleee/EDM "$TP/EDM" "$(pin edm)"
apply_patch "$TP/EDM" "$HERE/patches/edm.patch"
echo "[3/4] MegaLoc (gmberton/MegaLoc @ $(pin megaloc | cut -c1-9))"
clone_pinned https://github.com/gmberton/MegaLoc "$TP/MegaLoc" "$(pin megaloc)"
echo "[3b/4] MVSFormer++ (maybeLx/MVSFormerPlusPlus, SDPA-patched for Blackwell)"
MVS_PIN="$("$PY" - "$HERE/moge3/configs/versions.json" <<'E'
import json,sys
print(json.load(open(sys.argv[1]))["sources"]["mvsformerpp"]["commit"])
E
)"
if [ -d "$TP/mvsformerpp" ] && [ ! -d "$TP/mvsformerpp/.git" ]; then
  # weights were staged before the repo existed: keep them, clone, put them back
  rm -rf /tmp/acam_mvs_keep && mkdir -p /tmp/acam_mvs_keep
  mv "$TP/mvsformerpp/weights" /tmp/acam_mvs_keep/ 2>/dev/null || true
  rm -rf "$TP/mvsformerpp"
fi
clone_pinned https://github.com/maybeLx/MVSFormerPlusPlus "$TP/mvsformerpp" "$MVS_PIN"
apply_patch "$TP/mvsformerpp" "$HERE/moge3/patches/mvsformerpp-sdpa.patch"
if [ -d /tmp/acam_mvs_keep/weights ]; then
  mkdir -p "$TP/mvsformerpp/weights"
  mv /tmp/acam_mvs_keep/weights/* "$TP/mvsformerpp/weights/" 2>/dev/null || true
  rm -rf /tmp/acam_mvs_keep
fi
mkdir -p "$TP/mvsformerpp/weights"
[ -f "$TP/mvsformerpp/weights/model_best.pth" ] || { [ -n "${ACAM_MVS_CHECKPOINT:-}" ] && cp "$ACAM_MVS_CHECKPOINT" "$TP/mvsformerpp/weights/model_best.pth" || true; }
[ -f "$TP/mvsformerpp/weights/config.json" ] || { [ -n "${ACAM_MVS_CONFIG:-}" ] && cp "$ACAM_MVS_CONFIG" "$TP/mvsformerpp/weights/config.json" || true; }

if [ "$BUILD" = 1 ]; then
  # No build isolation: an isolated build pulls the newest pybind11, whose internals ABI differs
  # from the pycolmap 4.0.4 / pyceres 2.6 wheels; pygluemap then imports but rejects every
  # pycolmap object at bundle adjustment. Build against the env's pinned pybind11 instead.
  echo "building pygluemap (editable, pybind11 3.0.3, no build isolation)"
  "$PY" -m pip install "pybind11==3.0.3" "scikit-build-core==1.0.3" "pyceres==2.6"
  (cd "$TP/gluemap" && CMAKE_PREFIX_PATH="${CONDA_PREFIX:-}" "$PY" -m pip install --no-deps --no-build-isolation -e .)
  PYTHONPATH="$HERE:$TP/gluemap" "$PY" -m acam.engine_check
fi

if [ "$DOWNLOAD" = 1 ]; then
  echo "[4/4] checkpoints (sha256-verified)"
  GC="$TP/gluemap/checkpoints"; HF=https://huggingface.co
  fetch https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt "$GC/dino_salad.ckpt" dino_salad.ckpt
  fetch $HF/facebook/VGGSfM/resolve/643a1eb2069dad9b4cff071960323542477272e3/vggsfm_v2_tracker.pt \
    "$GC/vggsfm_v2_0_0_track_predictor.bin" vggsfm_v2_0_0_track_predictor.bin
  fetch $HF/yyfz233/Pi3/resolve/ae722e7039287d0c8fde9f11f197f804f44b510c/model.safetensors "$GC/pi3.safetensors" pi3.safetensors
  fetch $HF/doppelgangers25/doppelgangers_plusplus/resolve/a274834beb3589b5b549d0a4ceed6d9e08fdfe05/checkpoint-dg%2Bvisym.pth \
    "$GC/checkpoint-dg+visym.pth" checkpoint-dg+visym.pth
  fetch $HF/gberton/MegaLoc/resolve/37bb43d65dd6388d1578052de5eb0bcdceb497e7/model.safetensors \
    "$TP/checkpoints/megaloc/model.safetensors" megaloc
  fetch $HF/spaces/xi-li/EDM/resolve/cce956c112973032577c9f94b186e3ef1ef03880/weights/edm_outdoor.ckpt \
    "$TP/EDM/weights/edm_outdoor.ckpt" edm
fi

if [ -f "$TP/EDM/weights/edm_outdoor.ckpt" ]; then verify "$TP/EDM/weights/edm_outdoor.ckpt" edm && echo "EDM weights present and verified"
else echo "NOTE: EDM weights missing; run this script without --no-checkpoints"; fi
MVS_SHA="$("$PY" - "$HERE/moge3/configs/versions.json" <<'E'
import json,sys
print(json.load(open(sys.argv[1]))["weights"]["mvsformerpp.pth"]["sha256"])
E
)"
if [ -f "$TP/mvsformerpp/weights/model_best.pth" ]; then
  [ "$(sha256sum "$TP/mvsformerpp/weights/model_best.pth" | cut -d' ' -f1)" = "$MVS_SHA" ] \
    && echo "MVSFormer++ weights present and verified" \
    || { echo "SHA256 mismatch for $TP/mvsformerpp/weights/model_best.pth" >&2; exit 1; }
  [ -f "$TP/mvsformerpp/weights/config.json" ] || echo "NOTE: MVSFormer++ config.json missing next to model_best.pth"
else echo "NOTE: MVSFormer++ weights missing. Put model_best.pth + config.json in $TP/mvsformerpp/weights/ or export ACAM_MVS_CHECKPOINT/ACAM_MVS_CONFIG"; fi
# The TNT checkpoint unpickles ConfigParser, which imports easydict.
"$PY" -m pip install easydict tensorboardX
echo "next: ./run.sh doctor"
