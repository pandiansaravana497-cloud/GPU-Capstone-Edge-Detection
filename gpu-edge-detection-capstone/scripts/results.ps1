# Generate result images, benchmark tables, graphs and the final report (docs\CAPSTONE_REPORT.md).
#   powershell -ExecutionPolicy Bypass -File scripts\results.ps1          (full run, a few minutes)
#   powershell -ExecutionPolicy Bypass -File scripts\results.ps1 -Quick   (faster, fewer repeats)
param([switch]$Quick)

. "$PSScriptRoot\common.ps1"
Ensure-Setup

Write-Step "Measuring performance and generating results (close other heavy programs for cleaner numbers)"
if ($Quick) { & $VenvPython scripts\generate_results.py --quick } else { & $VenvPython scripts\generate_results.py }
Assert-Ok "generating results"

Write-Host ""
Write-Host "Done. Open docs\CAPSTONE_REPORT.md and the results\ folder." -ForegroundColor Green
exit 0
