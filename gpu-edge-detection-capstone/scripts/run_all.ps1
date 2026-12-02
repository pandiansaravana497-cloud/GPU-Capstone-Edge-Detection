# Everything in one command: setup (if needed) -> tests -> results -> report.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
param([switch]$Quick)

. "$PSScriptRoot\common.ps1"
Ensure-Setup

& (Join-Path $PSScriptRoot "test.ps1")
if ($LASTEXITCODE -ne 0) { Write-Host "Stopping because tests failed." -ForegroundColor Red; exit 1 }

if ($Quick) { & (Join-Path $PSScriptRoot "results.ps1") -Quick } else { & (Join-Path $PSScriptRoot "results.ps1") }
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ""
Write-Host "ALL DONE. Your capstone report: docs\CAPSTONE_REPORT.md" -ForegroundColor Green
exit 0
