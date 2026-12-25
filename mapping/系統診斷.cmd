@echo off
chcp 65001 >nul
title 無人機自動建圖巡航系統 - 系統診斷
if not exist "%~dp0scripts\windows-launch.ps1" (
  echo 這個檔案被單獨複製出來了，所以找不到程式。
  echo 請刪掉這一份，回到原本的 mapping 資料夾，對它按右鍵選「傳送到」→「桌面（建立捷徑）」。
  pause
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows-launch.ps1" -Diagnose
set "diagnoseCode=%ERRORLEVEL%"
echo.
echo 您可以直接截圖上方畫面，或將診斷紀錄檔交給工程人員。
pause
exit /b %diagnoseCode%
