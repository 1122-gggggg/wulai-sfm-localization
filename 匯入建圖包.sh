#!/usr/bin/env bash
set -eu
root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime="${SFM_VENV_DIR:-$root_dir/.venv}/bin/python"
if [[ ! -x "$runtime" ]]; then
    echo "請先安裝定位系統的執行環境，找不到 $runtime" >&2
    exit 1
fi
exec "$runtime" "$root_dir/tools/import_acam.py" "$@"
