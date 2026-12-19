@echo off
chcp 65001 >nul
title 無人機自動建圖巡航系統 - 系統診斷
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows-launch.ps1" -Diagnose
set "diagnoseCode=%ERRORLEVEL%"
echo.
echo 您可以直接截圖上方畫面，或將診斷紀錄檔交給工程人員。
pause
exit /b %diagnoseCode%
