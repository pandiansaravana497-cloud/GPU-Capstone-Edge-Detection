# Requirement checklist

Sources actually read: the reference repository's **README.md** and **Makefile**
(https://github.com/alex-n-braun/coursera_cuda_advanced_libraries). The individual source files
(`edgeDetection.cpp`, `filter.hpp`, `cuda_kernels.cu`, ...) could **not** be opened during analysis (the fetch was
rejected / rate limited), so their roles below are taken from the README's description, not from reading the code.
Nothing here is invented beyond what those two files state.

Status legend: **DONE** = implemented and tested in this project. **DONE (CPU only)** = implemented and tested, but not
on a GPU. **PARTIAL** = a simplified or different version. **UNVERIFIED** = written but never compiled/run.
**NOT POSSIBLE** = needs hardware this PC lacks. **NOT DONE** = deliberately left out.

## Part A - Requirements of the reference repository

| # | Requirement in the reference | NVIDIA-specific? | Status here | Where / why |
|---|---|---|---|---|
| A1 | Application loads an image or a video from disk, processes it, writes an image or video | No | DONE | `image_io.py`, `video.py`, `cli.py` |
| A2 | Step 1: convert `uint8` image to `float` | No (a CUDA kernel there) | DONE | `preprocessing.py` |
| A3 | Step 2: RGB -> grayscale (cuDNN convolution) | The *cuDNN* implementation is | DONE (CPU only) | Same maths in NumPy / OpenCV; no cuDNN |
| A4 | Step 3: Sobel (horizontal + vertical), absolute value, reduce to 1 channel | The cuDNN implementation is | PARTIAL | Sobel + magnitude `sqrt(gx^2+gy^2)` instead of abs + 2->1 channel convolution |
| A5 | Step 4: loop n times: smoothing convolution + intensity limit (`pointwiseMin`) | The cuDNN implementation is | PARTIAL | `thicken`: box blur, boost, clamp |
| A6 | Step 5: convolution that reduces intensity in flat regions + cut-off | The cuDNN implementation is | NOT DONE | Not reproduced; documented in the report (section 9) |
| A7 | Step 6: broadcast edges to 4 channels (RGBA), `pointwiseHalo` blend with the original, set alpha | CUDA kernels there | PARTIAL | Blend implemented (`overlay`); RGBA/alpha output not produced |
| A8 | Step 7: convert float image back to `uint8` | No | DONE | `to_uint8` |
| A9 | cuDNN convolution wrapper class (`Convolution`), cuDNN handle/descriptor management (`GpuSession`) | **Yes** (cuDNN) | NOT POSSIBLE | cuDNN runs only on NVIDIA GPUs |
| A10 | Custom CUDA kernels (`cuda_kernels.cu`) | **Yes** (CUDA) | UNVERIFIED | Own, different kernel set in `src/cuda_reference/`; never compiled with `nvcc` |
| A11 | GPU memory management (`GpuBlob`, `ImageGPU`), CPU<->GPU transfers | **Yes** | UNVERIFIED / PARTIAL | CUDA reference does raw `cudaMalloc/cudaMemcpy`; OpenCL path uses `UMat` transfers |
| A12 | CUDA graph that records the per-frame GPU work and replays it for video | **Yes** (CUDA graphs) | NOT POSSIBLE | No CUDA device; not attempted in the unverified CUDA code either |
| A13 | Command line: `--input`, `--output`; image or video chosen by file | No | DONE | `python -m edge_detection image|video` |
| A14 | Timing class; reports time incl. file I/O, excl. I/O, GPU-only | No | DONE (CPU only) | `timing.py`, `video.py` (read / compute / write per frame) |
| A15 | Runtime-improvement study (fewer allocations, handle re-use, caching, CUDA graph) with tables | Mostly | NOT POSSIBLE / PARTIAL | Replaced by a per-stage profile and resolution scaling study (`benchmark.py`) |
| A16 | Learning objective: learn cuDNN | **Yes** | NOT POSSIBLE | No NVIDIA GPU |
| A17 | Learning objective: learn CUDA graphs | **Yes** | NOT POSSIBLE | No NVIDIA GPU |
| A18 | Learning objective: understand the performance impact of various steps | No | DONE (CPU only) | Stage profile, scaling, I/O share |
| A19 | Folder layout: `.vscode/ data/ include/ src/ bin/`, `.clang-format`, `.clang-tidy`, `.gitignore`, `LICENSE`, `Makefile`, `README.md` | No | DONE | All present (clang config files are plain config, never run) |
| A20 | Makefile targets `all`, `run`, `clean`, `tidy`, `compile_commands`, `help` | No | PARTIAL | `help`, `clean`, `run`, `cuda`, `run-cuda`, `test`, `results`, `info`; no `tidy` / `compile_commands` |
| A21 | Dependencies: CUDA Toolkit 12.5, cuDNN, OpenCV, FreeImage; tested on Ubuntu 24.04 x86-64 | cuDNN/CUDA yes | PARTIAL | Only OpenCV is used (also replaces FreeImage). Windows 11 target instead of Ubuntu |
| A22 | Example data `Lena.png` and result image | No | NOT DONE | Not downloadable here; synthetic sample image/video generated instead |
| A23 | License GPL-3.0 | No | DIFFERENT | This project is independent MIT-licensed code; no code copied from the GPL repository |

## Part B - Requirements you added in your request

| # | Requirement | Status | Where |
|---|---|---|---|
| B1 | Professional project structure (`.vscode`, `data`, `include`, `src`, `bin`, `docs`, `results`, `tests`, `Makefile`, `README.md`, `.gitignore`, `LICENSE`, config files) | DONE | Project root |
| B2 | Image loading | DONE | `image_io.py`, `tests/test_image_loading.py` |
| B3 | Image preprocessing | DONE | `preprocessing.py`, `tests/test_preprocessing.py` |
| B4 | Grayscale conversion | DONE (CPU only) | `backend_numpy.py`, `backend_opencv.py`, `tests/test_grayscale.py` |
| B5 | Edge detection + Sobel | DONE (CPU only) | same, `tests/test_sobel.py` |
| B6 | Gaussian filtering | DONE (CPU only) | same, `tests/test_gaussian.py` |
| B7 | Image comparison | DONE | `compare.py` (MAE, RMSE, PSNR, max diff, heat-map, side-by-side) |
| B8 | Video processing | DONE (CPU only) | `video.py`, `tests/test_video.py` |
| B9 | Performance measurement | DONE | `timing.py`, `memory.py`, `benchmark.py` |
| B10 | CPU execution | DONE | `numpy-cpu`, `opencv-cpu` |
| B11 | GPU execution "wherever supported" | PARTIAL | `opencv-opencl` runs **only** if OpenCV finds an OpenCL GPU. It could not be tested on a real GPU by the author. |
| B12 | Preserve the original CUDA implementation as a separate reference | PARTIAL / UNVERIFIED | Not copied (GPL, cuDNN-based, would be academically questionable to pass off); link to the original + own small CUDA reference in `src/cuda_reference/` |
| B13 | Investigate Intel GPU options | DONE | `HARDWARE_COMPATIBILITY.md` |
| B14 | Never report CPU execution as GPU execution | DONE | Backend `kind` labels, `gpu_info.py`, tests in `test_gpu_availability.py` |
| B15 | Documentation: abstract ... references | DONE | `docs/CAPSTONE_REPORT.md` (generated from `docs/report_template.md` + real results) |
| B16 | Tests for loading, preprocessing, grayscale, Gaussian, Sobel, video, CPU performance, GPU availability | DONE | `tests/` (72 tests) |
| B17 | Execution-time, CPU benchmark, comparison tables, graphs, memory | DONE | `results/` |
| B18 | GPU benchmark only when genuine | DONE | Skipped and recorded as skipped when no OpenCL GPU exists |
| B19 | Windows setup, run, test and results scripts | DONE (not run on Windows by the author) | `scripts/*.ps1`, `*.bat` |
| B20 | One-command execution | DONE (not run on Windows by the author) | `run_all.bat` |
| B21 | No fabricated results | DONE | Report numbers are read from `results/*.json` written by the benchmark code |
