# Run all tests. Output is also saved to results\test_results.txt
. "$PSScriptRoot\common.ps1"
Ensure-Setup

Write-Step "Running the test suite"
& $VenvPython scripts\run_tests.py
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "Some tests failed - see results\test_results.txt" -ForegroundColor Red
} else {
    Write-Host "All tests passed." -ForegroundColor Green
}
exit $code
