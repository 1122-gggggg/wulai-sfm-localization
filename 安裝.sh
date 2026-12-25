#!/usr/bin/env bash
# 一次裝好定位端：系統套件、Python 環境、模型權重、示範地圖。中斷或失敗時重跑同一行即可。
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
incomplete="$root_dir/執行環境/.install_incomplete"
log="$root_dir/執行環境/安裝紀錄.log"

step="第 0 步「檢查電腦」"
hint="照上面「無法繼續」那一行處理。"
on_exit() {
  local status=$?
  (( status == 0 )) && return
  printf '\n[安裝] ✗ 失敗在%s。\n[安裝]   怎麼辦：%s\n[安裝]   處理好後重新執行 bash 安裝.sh，已完成的部分不會重做。\n[安裝]   仍然失敗時，把這個檔案傳給維護者：%s\n' \
    "$step" "$hint" "$log" >&2
}
trap on_exit EXIT
# Errors also go to the log; progress bars stay on the terminal.
mkdir -p "$root_dir/執行環境"
: >"$log"
exec 2> >(tee -a "$log" >&2)

begin() {  # begin N title hint
  step="第 $1 步「$2」"
  hint="$3"
  echo "[安裝] $1/3 $2"
  echo "[安裝] $1/3 $2" >>"$log"
}

fail() {
  printf '[安裝] 無法繼續：%s\n' "$@" >&2
  exit 1
}

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  fail "定位程式只能在 x86_64 的 Linux 或 Windows WSL2 執行；Mac 沒有 NVIDIA 顯示卡，無法使用。"
fi
if [[ ! -e "$root_dir/.git" ]]; then
  fail "請勿使用 GitHub 的 Download ZIP，改用：git clone https://github.com/1122-gggggg/wulai-sfm-localization"
fi
if [[ "$root_dir" == /mnt/* ]] && grep -qi microsoft /proc/version; then
  fail "程式放在 Windows 磁碟（$root_dir），在這裡執行會很慢或失敗。請輸入 cd ~ 之後，重新執行 README 的 git clone 那兩行。"
fi
if ! command -v apt-get >/dev/null 2>&1; then
  fail "目前只支援 Ubuntu 22.04 與 24.04。"
fi
if ! nvidia-smi -L 2>/dev/null | grep -q GPU; then
  if grep -qi microsoft /proc/version; then
    fail "WSL 看不到 NVIDIA 顯示卡。請在 Windows（不是在 WSL 裡）安裝或更新 NVIDIA 驅動程式，重新開機後再試。"
  fi
  fail "找不到 NVIDIA 顯示卡或驅動程式。請在「軟體與更新 → 額外驅動程式」安裝 NVIDIA 驅動，重新開機後再試。"
fi
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if (( ${driver%%.*} < 525 )); then  # the oldest driver that runs CUDA 12 programs
  fail "NVIDIA 驅動程式太舊（$driver，至少要 525）。請更新後重新開機再試；Windows 使用者要在 Windows 裡更新。"
fi
if [[ ! -x "$root_dir/.venv/bin/python" ]] \
   && (( $(df --output=avail -k "$root_dir" | tail -1) < 15 * 1024 * 1024 )); then
  fail "硬碟空間不足，至少需要 15 GB 可用空間。"
fi

touch "$incomplete"

# pip restarts nothing after a stalled download; finished packages stay in its cache, so try again.
retry() {
  local attempt
  for attempt in 1 2 3; do
    "$@" && return
    echo "[安裝] 沒有成功（可能是網路中斷），重試中（$attempt/3）" >&2
    sleep 5
  done
  return 1
}
export PIP_TIMEOUT=120

sudo=()
[[ "$(id -u)" == "0" ]] || sudo=(sudo)
begin 1 "系統套件" "確認網路正常、登入密碼打對。剛開機時系統可能正在自動更新（訊息含 lock），等 10 分鐘再試。"
echo "[安裝] 可能會要求輸入你的登入密碼，輸入時畫面不會顯示"
"${sudo[@]}" apt-get update
# On 22.04 python3-tk provides python3.10-tk; on 24.04 it comes from deadsnakes.
packages=(git ca-certificates ffmpeg python3.10 python3.10-venv python3.10-tk fonts-noto-cjk)
if ! apt-cache show python3.10-venv >/dev/null 2>&1; then
  echo "[安裝] 這個 Ubuntu 版本沒有 Python 3.10，改從 deadsnakes 套件庫安裝"
  "${sudo[@]}" apt-get install -y software-properties-common
  "${sudo[@]}" add-apt-repository -y ppa:deadsnakes/ppa
fi
"${sudo[@]}" apt-get install -y "${packages[@]}"

begin 2 "Python 環境" "確認網路正常、硬碟還有 15 GB 以上，再重新執行。"
echo "[安裝] 下載約 4 GB，視網路需要數分鐘到數十分鐘；畫面暫時不動是正常的"
SFM_PYTHON=/usr/bin/python3.10 retry bash "$root_dir/tools/install_runtime.sh"

begin 3 "模型權重與示範地圖" "確認網路能連到 github.com 和 huggingface.co（公司或學校網路可能擋住，可改用手機熱點）。"
retry "$root_dir/.venv/bin/python" "$root_dir/tools/download_assets.py"

rm -f "$incomplete"
echo "[安裝] 全部完成。啟動示範：bash 一鍵啟動.sh"
