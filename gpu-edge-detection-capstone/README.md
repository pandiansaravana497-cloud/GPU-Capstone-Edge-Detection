# GPU-Accelerated Image and Video Edge Detection (Capstone)

Edge detection for images and video (grayscale -> Gaussian -> Sobel -> edge thickening -> overlay), modelled on the
Coursera GPU Programming Specialization capstone
[alex-n-braun/coursera_cuda_advanced_libraries](https://github.com/alex-n-braun/coursera_cuda_advanced_libraries)
(CUDA + cuDNN + CUDA graphs).

## Read this first: what runs where

| Component | Runs on | Status |
|---|---|---|
| `numpy-cpu` (hand-written NumPy) | CPU | **Works, tested** |
| `opencv-cpu` (OpenCV) | CPU | **Works, tested** |
| `opencv-opencl` (OpenCV UMat / OpenCL) | Your Intel GPU, *if* OpenCL exposes it | **Experimental.** Refuses to run if no OpenCL GPU is found. Not tested on a real GPU by the author |
| CUDA reference (`src/cuda_reference`) | NVIDIA GPUs only | **Unverified.** Never compiled or run. Cannot run on Intel graphics |

Your PC has Intel graphics and no NVIDIA GPU, so **CUDA, cuDNN and CUDA graphs cannot run on it.** This project never
reports CPU work as GPU work. See `docs/HARDWARE_COMPATIBILITY.md`.

If your capstone rubric demands proof of CUDA execution on an NVIDIA GPU, this project cannot supply that on your PC.

## Quick start (Windows 11)

1. Install Python 3.12 from python.org (tick **Add python.exe to PATH**).
2. Unzip this folder, open it, and double-click **`run_all.bat`** (or run it in Command Prompt / PowerShell).

It creates a private environment (`.venv`), installs numpy / opencv-python / matplotlib, creates sample data, runs the
tests, measures performance on **your** machine, draws graphs and writes `docs\CAPSTONE_REPORT.md`.

Step by step, if you prefer:

| Command | What it does |
|---|---|
| `setup.bat` | Creates `.venv`, installs packages, creates `data\sample_image.png` / `sample_video.avi`, prints a hardware report |
| `run.bat` | Processes the sample image and video (CPU). Outputs in `results\images` and `results\videos` |
| `test.bat` | Runs the 72 tests, saves `results\test_results.txt` |
| `results.bat` | Benchmarks, comparison images, graphs, and regenerates the report (`results.bat -Quick` is faster) |
| `run_all.bat` | All of the above |

If PowerShell complains about scripts, use the `.bat` files: they start PowerShell with `-ExecutionPolicy Bypass` for
that one run only.

### Using the program directly
```
.venv\Scripts\python -m edge_detection info                       # what hardware / backends are available
.venv\Scripts\python -m edge_detection image --backend opencv-cpu
.venv\Scripts\python -m edge_detection image --backend gpu         # only works if "info" shows GPU=True
.venv\Scripts\python -m edge_detection video --input data\sample_video.avi --output results\videos\out.avi
.venv\Scripts\python -m edge_detection image --input C:\pics\photo.jpg --output results\images\photo.png
```
(Set `set PYTHONPATH=src` first in Command Prompt, or use the `.bat` files / VS Code, which do it for you.)
Exit code 2 means the requested backend is unavailable.

## Important: the numbers shipped in this zip

This zip contains a **sample run produced on the author's Linux test sandbox (1 CPU core), not on your PC**. The report
says so in a warning at the top. Run `run_all.bat` on your computer to replace `results\` and
`docs\CAPSTONE_REPORT.md` with your own measurements before you use them for anything. Edit `project_config.json`
to put your name in the report.

## Project layout
```
.vscode/            VS Code settings, tasks, debug configs
bin/                CUDA executable output (stays empty without NVIDIA hardware)
data/               synthetic sample image + video
docs/               CAPSTONE_REPORT.md (generated), report_template.md, REQUIREMENTS_CHECKLIST.md, HARDWARE_COMPATIBILITY.md
include/            edge_cuda.h  (CUDA reference header)
results/            images, graphs, CSV/JSON measurements, test log
scripts/            PowerShell + Python automation
src/edge_detection/ the Python package (backends, I/O, benchmark, graphs, CLI)
src/cuda_reference/ CUDA reference (unverified)
tests/              unittest test suite
Makefile            CUDA reference build + shortcuts (Linux/WSL)
```

## Tests
72 tests cover image loading, preprocessing, grayscale, Gaussian, Sobel, video, CPU performance tooling and GPU
availability detection (including mocked cases that prove a CPU-type OpenCL device is never called a GPU). One test only
runs when a real OpenCL GPU exists.

## What was and was not verified by the author
* Verified (Linux, Python 3.12, NumPy 2.5, OpenCV 5.0): all Python code, all tests, the benchmark, graphs, report.
* **Not** verified: the PowerShell/`.bat` scripts on Windows, the OpenCL path on a real GPU, the CUDA code (only a
  syntax check of `edge_kernels.cu` with stand-in CUDA declarations; `edge_cuda_main.cpp` unchecked).
* If something fails on Windows, copy the error text; the Python side has been exercised, so problems are most likely in
  script/driver/environment details.

## Differences from the reference project
Simplified algorithm (no flat-region suppression or RGBA output), no cuDNN, no CUDA graphs, synthetic sample data,
MIT license with no code copied from the GPL-3.0 reference. Details: `docs/REQUIREMENTS_CHECKLIST.md`.

## Academic honesty
This project was generated with AI assistance. Read and understand it, state its origin as your course requires, and
do not present the sandbox measurements or the unverified CUDA code as your own results.
