# 場域地圖定位系統

用無人機影片建立場域的 3D 地圖，再用地圖即時算出無人機的位置。分成兩部分，可以裝在同一台或不同台電腦：

| 部分 | 做什麼 | 說明 |
|---|---|---|
| **定位** | 匯入地圖，用影片或真機畫面算出位置 | 本頁 |
| **建圖** | 無人機影片 → 3D 地圖 → 地圖 ZIP | [`mapping/README.md`](mapping/README.md) |

## 1. 先確認電腦能不能用

| 電腦 | 定位 |
|---|---|
| Windows 10（21H2 以上）或 11，有 NVIDIA 顯示卡 | 可用影片定位；**不能連真機** |
| Ubuntu 22.04 或 24.04，有 NVIDIA 顯示卡 | 可用影片定位，也可連真機 |
| Mac、沒有 NVIDIA 顯示卡的電腦 | **不能用**，請換一台電腦 |

- 顯示卡：NVIDIA RTX 20 系列以上，顯示記憶體 8 GB。GTX 10 系列以前的不能用。
  只在 RTX 5060 上量過速度，其他型號啟動時會顯示提醒，但不會擋下。
- 硬碟至少留 15 GB，安裝時需要網路（下載約 4 GB）。

## 2. 安裝

### Windows（先裝 Ubuntu）

1. 到 NVIDIA 官網更新顯示卡驅動程式，重新開機。
2. 按「開始」，輸入 `PowerShell`，按右鍵選「以系統管理員身分執行」，貼上：

   ```powershell
   wsl --install -d Ubuntu-22.04
   ```

3. 重新開機。會跳出 Ubuntu 視窗，依畫面設定一組帳號和密碼（輸入密碼時畫面不會顯示，這是正常的）。
4. 之後從「開始」選單開啟 **Ubuntu-22.04**，在那個視窗繼續做下面的 Ubuntu 步驟。

### Ubuntu

開啟「終端機」，一次貼上一行，按 Enter：

```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/1122-gggggg/wulai-sfm-localization
cd wulai-sfm-localization
bash 安裝.sh
```

看到 `[安裝] 全部完成` 就好了。中途失敗或斷網，重新執行 `bash 安裝.sh` 即可。
請勿使用 GitHub 網頁的 Download ZIP，那樣下載的資料夾無法執行。

## 3. 第一次試用（示範地圖）

```bash
cd ~/wulai-sfm-localization
bash 一鍵啟動.sh
```

會自動開啟示範地圖和示範影片，不連接真機、不會起飛：

- 視窗左上角是 `SIM Parrot ANAFI`，代表目前是模擬。
- 剛開始會顯示紅色 `LOST`，等模型載入並找到位置後，左邊地圖上的位置會跟著影片移動。
- 詢問要不要標路徑點時，選 **No**。
- **練習時不要按上方的「真機串流」。**

## 4. 使用自己的地圖

1. 在建圖電腦完成地圖，按「匯出場域 ZIP」（見 [`mapping/README.md`](mapping/README.md)），把 ZIP 複製到這台電腦。
   Windows 的「下載」資料夾在 Ubuntu 裡是 `/mnt/c/Users/你的名字/Downloads`。
2. 執行 `bash 一鍵啟動.sh`，用視窗右下角「＋ 新增地圖」選那個 ZIP。
   匯入時會重新計算檢索資料，大地圖需要數分鐘。
3. 關閉視窗，再執行一次 `bash 一鍵啟動.sh`。有兩張以上地圖時會先出現清單，選你的地圖，再選影片。
   清單視窗也有「匯入地圖 ZIP…」，之後可以直接從這裡匯入。

影片必須在**同一個場域**拍攝，而且使用匯出 ZIP 時選的那台**定位相機**，否則會一直找不到位置。

## 5. 連接真機

只能在 Ubuntu 電腦（不是 Windows 的 WSL）進行，而且只能由受過訓練的現場操作員操作。
開始前請讀 [`控制介面程式/SAFETY.md`](控制介面程式/SAFETY.md)。

- 先照第 4 節用影片確認地圖可以定位，再在同一個視窗按「真機串流」連接 Parrot ANAFI。
- 匯入的地圖預設鎖住自動飛行。地圖座標沒有公尺刻度，系統**沒有避障**。
- 電腦上若已有任務地圖（`river_site`），`bash 一鍵啟動.sh` 會**直接進入真機模式**；
  只想看影片時改用 `VIDEO=/完整路徑/影片.mp4 bash 一鍵啟動.sh`。

起飛、降落與即時飛行控制只能由現場操作員在桌面 UI 執行。任何 agent 或自動化
都不得代為起飛。請先完成離線影片、地面、模擬與拆槳測試。

## 6. 常見問題

| 看到的訊息 | 處理方式 |
|---|---|
| `找不到 NVIDIA 顯示卡或驅動程式`、`WSL 看不到 NVIDIA 顯示卡` | 更新 NVIDIA 驅動程式並重新開機。Windows 使用者要在 Windows 裡更新，不是在 Ubuntu 裡 |
| `這台電腦尚未完成安裝` | 重新執行 `bash 安裝.sh` |
| `請勿使用 GitHub 的 Download ZIP` | 刪掉資料夾，改用第 2 節的 `git clone` |
| `無法下載 …` | 檢查網路後重新執行 `bash 安裝.sh` |
| `找不到可用的本機 X/XWayland DISPLAY`、視窗沒有出現 | Windows：在 PowerShell 執行 `wsl --update` 和 `wsl --shutdown`，再重開 Ubuntu |
| `無法開啟 ZIP（檔案可能損壞或未複製完整）` | 從建圖電腦重新複製 ZIP |
| 影片在播，但一直是 `LOST` | 影片和地圖不是同一個場域、不是同一台相機，或畫面太晃、太暗 |

程式維護者請看 [`工作區維護說明.md`](工作區維護說明.md)。
