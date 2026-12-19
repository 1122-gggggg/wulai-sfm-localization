#!/usr/bin/env bash
# 無人機自動建圖巡航系統 - desktop application (GTK 3). Double-click the desktop shortcut (安裝桌面捷徑.sh) or run ./gui.sh
# Needs python3 with PyGObject + GTK 3 (Ubuntu desktop: python3-gi, gir1.2-gtk-3.0 are preinstalled) and a graphical session.
#
# 雙擊啟動時看不到終端機，所以所有輸出都寫進 acam_gui/gui.log（超過 1 MB 自動輪轉），
# 錯誤彈窗會直接告訴你這個路徑；要回報問題時把這個檔案給工程人員即可。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ACAM_GUI_PYTHON:-/usr/bin/python3}"
LOG="$HERE/acam_gui/gui.log"
if [ "${1:-}" = "--diagnose" ]; then
  command -v "$PY" >/dev/null || { echo "找不到 Python：$PY。請安裝 python3 或設定 ACAM_GUI_PYTHON。" >&2; exit 3; }
  exec "$PY" "$HERE/gui/diagnostics.py"
fi
mkdir -p "$HERE/acam_gui" || { echo "無法寫入任務資料夾：$HERE/acam_gui" >&2; exit 3; }
terminal=0
[ -t 2 ] && terminal=1
if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG")" -gt 1048576 ]; then
  mv -f "$LOG" "$LOG.1"
fi
if [ -t 2 ]; then
  exec > >(tee -a "$LOG") 2>&1   # 終端機執行：畫面和日誌同時有
else
  exec >>"$LOG" 2>&1             # 雙擊啟動：只寫日誌
fi

fail() { # message; shown in a dialog when started from the desktop (no terminal)
  echo "FATAL: $1" >&2
  if [ "$terminal" -eq 0 ] && command -v zenity >/dev/null 2>&1; then
    zenity --error --no-markup --title="無人機自動建圖巡航系統" \
      --text="$1

詳細錯誤請看：
$LOG" >/dev/null 2>&1 || true
  fi
  exit 3
}

"$PY" -c "import sys; assert sys.version_info >= (3,10)" || fail "需要 Python 3.10 以上。請執行 ./gui.sh --diagnose。"
"$PY" -c "import numpy, gi; gi.require_version('Gtk','3.0'); from gi.repository import Gtk" \
  || fail "缺少桌面元件。Ubuntu 請安裝 python3-gi gir1.2-gtk-3.0 python3-numpy。"
[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || fail "無法開啟圖形桌面。請在圖形桌面環境啟動（Windows + WSL2 請確認已執行 wsl --update 啟用 WSLg），或執行 ./gui.sh --diagnose。"

cd "$HERE"
"$PY" "$HERE/gui/app.py" "$@"
code=$?
[ "$code" -eq 0 ] || fail "程式異常結束（代碼 $code）。請先執行系統診斷（./gui.sh --diagnose 或雙擊「系統診斷.cmd」），並把上方日誌檔交給工程人員。"
