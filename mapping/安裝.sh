#!/usr/bin/env bash
# 一次裝好建圖端（原始版引擎，可匯出定位端用的場域 ZIP）。中斷或失敗時重跑同一行即可。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
ENV="$TP/envs/engine"
MAMBA="$TP/tools/micromamba"
MAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
MAMBA_SHA=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d

log="$HERE/安裝紀錄.log"
step="第 0 步「檢查電腦」"
hint="照上面「無法繼續」那一行處理。"
on_exit() {
  local status=$?
  [ "$status" = 0 ] && return
  printf '\n[安裝] ✗ 失敗在%s。\n[安裝]   怎麼辦：%s\n[安裝]   處理好後重新執行 bash 安裝.sh，已完成的部分不會重做。\n[安裝]   仍然失敗時，把這個檔案傳給維護者：%s\n' \
    "$step" "$hint" "$log" >&2
}
trap on_exit EXIT
# Errors also go to the log; progress bars stay on the terminal.
: >"$log"
exec 2> >(tee -a "$log" >&2)
begin() {  # begin N title hint
  step="第 $1 步「$2」"
  hint="$3"
  echo "[安裝] $1/5 $2"
  echo "[安裝] $1/5 $2" >>"$log"
}

fail() { printf '[安裝] 無法繼續：%s\n' "$@" >&2; exit 1; }
wsl() { grep -qi microsoft /proc/version; }

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || fail "建圖只能在 x86_64 的 Ubuntu 或 Windows WSL2 執行；Mac 不能用。"
command -v apt-get >/dev/null || fail "目前只支援 Ubuntu 22.04 與 24.04。"
case "$HERE" in
  *[[:space:]]*) fail "資料夾路徑不能有空白：$HERE。請改放在家目錄（~/wulai-sfm-localization）後再執行。" ;;
  /mnt/*) if wsl; then fail "請把程式放在 Ubuntu 家目錄（~），不要放在 Windows 磁碟 /mnt/ 底下。"; fi ;;
esac
vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 || true)"
if ! [ "$vram" -gt 0 ] 2>/dev/null; then
  wsl && fail "WSL 看不到 NVIDIA 顯示卡。請在 Windows（不是在 WSL 裡）更新 NVIDIA 驅動程式，重新開機後再試。"
  fail "找不到 NVIDIA 顯示卡或驅動程式。請在「軟體與更新 → 額外驅動程式」安裝，重新開機後再試。"
fi
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if [ "${driver%%.*}" -lt 525 ]; then  # the oldest driver that runs CUDA 12 programs
  fail "NVIDIA 驅動程式太舊（$driver，至少要 525）。請更新後重新開機再試；Windows 使用者要在 Windows 裡更新。"
fi
if [ "$(awk '/^MemTotal/{print $2}' /proc/meminfo)" -lt $((24 * 1024 * 1024)) ]; then
  wsl && fail "WSL 可用的記憶體不到 24 GB。電腦有 32 GB 以上時，請照 README「Windows」的說明調整 .wslconfig 後再試；不到 32 GB 的電腦無法建圖。"
  fail "記憶體不到 24 GB，無法建圖。"
fi
if [ ! -x "$ENV/bin/python" ] && [ "$(df --output=avail -k "$HERE" | tail -1)" -lt $((40 * 1024 * 1024)) ]; then
  fail "硬碟空間不足：安裝需要約 40 GB，建圖時另外需要空間。"
fi
[ "$vram" -ge 15000 ] || echo "[安裝] 注意：這張顯示卡只有 $(((vram + 512) / 1024)) GB 顯示記憶體，建圖建議 16 GB 以上；可以安裝，但建圖可能中途失敗。" >&2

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

sudo=(); [ "$(id -u)" = 0 ] || sudo=(sudo)
begin 1 "系統套件" "確認網路正常、登入密碼打對。剛開機時系統可能正在自動更新（訊息含 lock），等 10 分鐘再試。"
echo "[安裝] 可能會要求輸入你的登入密碼，輸入時畫面不會顯示"
"${sudo[@]}" apt-get update
"${sudo[@]}" apt-get install -y git curl wget ca-certificates ffmpeg zstd zenity build-essential libsm6 \
  python3-gi gir1.2-gtk-3.0 python3-numpy fonts-noto-cjk xdg-user-dirs

begin 2 "建圖引擎的 Python 環境" "確認網路正常、硬碟還有 40 GB 以上，再重新執行。"
if ! echo "$MAMBA_SHA  $MAMBA" | sha256sum --check --status 2>/dev/null; then
  mkdir -p "$TP/tools"
  curl -fL --retry 5 -o "$MAMBA" "$MAMBA_URL"
  echo "$MAMBA_SHA  $MAMBA" | sha256sum --check --status || fail "micromamba 下載不完整，請重新執行。"
  chmod +x "$MAMBA"
fi
export MAMBA_ROOT_PREFIX="$TP/envs/.mamba"
if [ ! -f "$ENV/.created" ]; then
  rm -rf "$ENV"
  retry "$MAMBA" create -y -p "$ENV" -c conda-forge --override-channels python=3.11 pip eigen=3.4.0 "ceres-solver=2.2.0=cpu*" \
    metis=5.1.0 libboost-devel=1.85.0 cxx-compiler=1.11.0 cmake ninja sysroot_linux-64=2.34 pybind11=3.0.3
  touch "$ENV/.created"
fi

begin 3 "引擎套件（下載約 5 GB）" "確認網路正常、硬碟空間足夠，再重新執行。"
retry "$ENV/bin/python" -m pip install --no-input -r "$HERE/environment/engine.requirements.txt"

begin 4 "引擎原始碼、模型權重（下載約 8 GB）與編譯" "下載中斷時確認網路能連到 github.com 和 huggingface.co，再重新執行。"
retry bash "$HERE/scripts/setup.sh"
"$MAMBA" run -p "$ENV" bash "$HERE/scripts/setup.sh" --build --no-checkpoints \
  || { hint="這是編譯或引擎檢查失敗，不是網路問題。請直接把紀錄檔傳給維護者。"; exit 1; }
# GlueMap fetches this backbone on the first run; get it now so mapping works offline.
retry "$ENV/bin/python" -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', trust_repo=True)"

begin 5 "檢查" "上面標示失敗的檢查項目就是問題所在，請把紀錄檔傳給維護者。"
"$HERE/run.sh" doctor
if wsl; then
  echo "[安裝] 全部完成。啟動：bash gui.sh（或在 Windows 雙擊 mapping 資料夾裡的「開啟地圖工作台.cmd」）"
else
  bash "$HERE/安裝桌面捷徑.sh"
  echo "[安裝] 全部完成。啟動：雙擊桌面的「無人機自動建圖巡航系統」，或執行 bash gui.sh"
fi
