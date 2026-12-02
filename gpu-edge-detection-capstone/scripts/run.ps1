# Process the sample image and the sample video.
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1                 (CPU, default)
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Backend numpy-cpu
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Backend gpu    (only if 'info' says the GPU backend is available)
param(
    [string]$Backend = "opencv-cpu",
    [string]$InputImage = "data\sample_image.png",
    [string]$InputVideo = "data\sample_video.avi"
)

. "$PSScriptRoot\common.ps1"
Ensure-Setup

Write-Step "Image: $InputImage  (backend: $Backend)"
& $VenvPython -m edge_detection image --input $InputImage --output "results\images\output_overlay.png" --backend $Backend
Assert-Ok "processing the image"

Write-Step "Video: $InputVideo  (backend: $Backend)"
& $VenvPython -m edge_detection video --input $InputVideo --output "results\videos\output_video.avi" --backend $Backend
Assert-Ok "processing the video"

Write-Host ""
Write-Host "Done. Open results\images\output_overlay.png and results\videos\output_video.avi" -ForegroundColor Green
exit 0
