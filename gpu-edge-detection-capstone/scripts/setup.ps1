# One-time setup: virtual environment, packages, sample data, hardware report.
# Run from the project folder:   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# (or just double-click setup.bat)

. "$PSScriptRoot\common.ps1"

Write-Step "1/5  Looking for Python 3"
$hasLauncher = $null -ne (Get-Command py -ErrorAction SilentlyContinue)
$hasPython = $null -ne (Get-Command python -ErrorAction SilentlyContinue)
if (-not $hasLauncher -and -not $hasPython) {
    Write-Host "Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and tick 'Add python.exe to PATH', then run this script again." -ForegroundColor Red
    exit 1
}
if ($hasLauncher) { & py -3 --version } else { & python --version }
Assert-Ok "running Python"

Write-Step "2/5  Creating the virtual environment (.venv) - a private folder for this project's packages"
if (Test-Path $VenvPython) {
    Write-Host "Already exists - reusing it."
} else {
    if ($hasLauncher) { & py -3 -m venv .venv } else { & python -m venv .venv }
    Assert-Ok "creating the virtual environment"
}

Write-Step "3/5  Installing packages from requirements.txt (numpy, opencv-python, matplotlib)"
& $VenvPython -m pip install --upgrade pip
Assert-Ok "upgrading pip"
& $VenvPython -m pip install -r requirements.txt
Assert-Ok "installing the packages"

Write-Step "4/5  Creating the sample image and sample video in data\"
& $VenvPython -m edge_detection make-data
Assert-Ok "creating the sample data"

Write-Step "5/5  Checking your hardware (this tells you honestly what can run)"
& $VenvPython -m edge_detection info
Assert-Ok "hardware check"

Write-Host ""
Write-Host "Setup finished. Next: run_all.bat  (tests + results + report) or run.bat (just process the sample image and video)." -ForegroundColor Green
exit 0
