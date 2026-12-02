@echo off
REM Double-click or run from Command Prompt. Starts scripts\run_all.ps1 without changing any system settings.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_all.ps1" %*
echo.
pause
