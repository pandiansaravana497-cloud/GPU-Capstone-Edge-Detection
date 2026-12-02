# Shared helpers for the PowerShell scripts (loaded with ". common.ps1").
# PowerShell 5.1 (the version that ships with Windows 11) is enough.

# Python writes warnings to stderr; "Continue" keeps PowerShell from treating that as a crash.
# We check $LASTEXITCODE explicitly after every important command instead.
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = Join-Path $Root "src"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

function Write-Step($message) {
    Write-Host ""
    Write-Host "==> $message" -ForegroundColor Cyan
}

function Assert-Ok($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "FAILED: $what (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit 1
    }
}

function Ensure-Setup {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "The project is not set up yet. Running setup first..." -ForegroundColor Yellow
        & (Join-Path $PSScriptRoot "setup.ps1")
        if ($LASTEXITCODE -ne 0) { exit 1 }
    }
}
