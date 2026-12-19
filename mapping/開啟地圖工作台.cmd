@echo off
chcp 65001 >nul
title 無人機自動建圖巡航系統 - 啟動器
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows-launch.ps1"
set "launchCode=%ERRORLEVEL%"
if not "%launchCode%"=="0" pause
exit /b %launchCode%
