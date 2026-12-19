param([switch]$Diagnose)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$project = Split-Path -Parent $PSScriptRoot
$distro = $env:ACAM_WSL_DISTRO
$repo = $env:ACAM_WSL_REPO
$logDir = Join-Path $env:LOCALAPPDATA 'a_click_a_map'
$log = Join-Path $logDir $(if ($Diagnose) { 'diagnostics.log' } else { 'launcher.log' })
$code = 1
try {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    Start-Transcript -LiteralPath $log -Force | Out-Null
    Write-Host '=================================================='
    Write-Host '  無人機自動建圖巡航系統（地圖工作台）'
    Write-Host '=================================================='
    Write-Host "系統資訊：Windows $([Environment]::OSVersion.Version)"
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw '這台電腦尚未安裝 WSL2。請通知工程人員安裝 WSL2、Ubuntu 22.04 與 WSLg 後再重新開啟。'
    }
    # A launcher opened in Explorer under \\wsl.localhost belongs to that distribution.
    if ($project -match '^\\\\(?:wsl\$|wsl\.localhost)\\([^\\]+)\\(.+)$') {
        if (-not $distro) { $distro = $Matches[1] }
        if (-not $repo) { $repo = '/' + $Matches[2].Replace('\', '/') }
    }
    $options = @()
    if ($distro) { $options = @('--distribution', $distro) }
    $kernel = & wsl.exe @options --cd '~' --exec uname -r
    if ($LASTEXITCODE -ne 0) {
        throw '無法啟動 Ubuntu 環境（WSL2）。請確認電腦已安裝 Ubuntu 22.04 且為 WSL2；若裝有多個 Linux 發行版，可設定環境變數 ACAM_WSL_DISTRO。'
    }
    Write-Host "Linux 核心：$kernel"
    if (-not $repo) {
        foreach ($candidate in @('wulai-sfm-localization/mapping', 'a_click_a_map', 'acam','Desktop/a_click_a_map', 'projects/a_click_a_map', '/opt/a_click_a_map', '/opt/acam')) {
            & wsl.exe @options --cd '~' --exec test -f "$candidate/gui.sh"
            if ($LASTEXITCODE -eq 0) {
                $repo = (& wsl.exe @options --cd '~' --exec realpath $candidate).Trim()
                break
            }
        }
    }
    if (-not $repo) {
        throw '在 Ubuntu 內找不到已安裝的「無人機地圖工作台」。請聯絡工程人員確認安裝位置，或將環境變數 ACAM_WSL_REPO 設為專案的 Linux 路徑。'
    }
    Write-Host "工作台位置：$repo"
    & wsl.exe @options --cd $repo --exec test -f gui.sh
    if ($LASTEXITCODE -ne 0) {
        throw "無法讀取 $repo/gui.sh，請確認 ACAM_WSL_REPO 與 Ubuntu 安裝是否完整。"
    }
    if ($Diagnose) {
        Write-Host ''
        Write-Host '正在執行系統環境檢查，請稍候...'
        Write-Host ''
    } else {
        Write-Host ''
        Write-Host '正在開啟地圖工作台視窗，初次啟動約需 5～10 秒，請稍候...'
        Write-Host '※ 工作台使用期間請保留這個視窗（不要按右上角關閉）；關閉主程式後此視窗會自動結束。'
        Write-Host ''
    }
    $launch = @('bash', './gui.sh')
    if ($Diagnose) { $launch += '--diagnose' }
    & wsl.exe @options --cd $repo --exec @launch
    $code = $LASTEXITCODE
    if ($code -ne 0 -and -not $Diagnose) {
        Write-Host ''
        Write-Host '無法正常開啟工作台。請照以下兩步處理：'
        Write-Host '  1. 雙擊資料夾內的「系統診斷.cmd」查看缺了什麼項目。'
        Write-Host '  2. 若視窗完全沒跳出來，可請工程人員在 PowerShell 執行 wsl --update 更新顯示元件（WSLg）。'
    }
} catch {
    Write-Host ''
    Write-Host "【啟動失敗】$($_.Exception.Message)"
} finally {
    Write-Host ''
    Write-Host "診斷紀錄檔案位置：$log"
    try { Stop-Transcript | Out-Null } catch {}
}
exit $code
