#!/usr/bin/env bash
# Original mapper: ./run.sh /path/to/videos --intrinsics camera.json (see README.md)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ACAM_PYTHON:-$HERE/third_party/envs/engine/bin/python}"   # built by 安裝.sh
[ -n "${ACAM_PYTHON:-}" ] || [ -x "$PY" ] || PY=python3
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m acam "$@"
