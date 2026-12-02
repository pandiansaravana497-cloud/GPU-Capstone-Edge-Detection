# GPU-Accelerated Image and Video Edge Detection: CPU, OpenCL and CUDA Approaches

**Author:** Your Name  
**Course:** Coursera GPU Programming Specialization - Capstone Project  
**Report generated:** 2026-12-02

> All measurements in this report were produced by `scripts/generate_results.py` on **Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39** (processor: x86_64, 1 logical CPUs, Python 3.12.3, NumPy 2.5.4, OpenCV 5.0.0) at 2026-12-02T12:09:51. They describe that machine only. To obtain numbers for your own PC run `run_all.bat`, which regenerates this report.  
> **WARNING: these numbers come from a Linux test machine used while the project was being built, NOT from a Windows PC. Run `run_all.bat` on your own computer to replace them with your own measurements before you use this report for anything.**

---

## Table of contents
1. Abstract
2. Introduction
3. Problem statement
4. Objectives
5. Existing system
6. Proposed system
7. System architecture
8. Methodology
9. Algorithms
10. Implementation details
11. Results
12. Performance analysis
13. Limitations
14. Conclusion
15. Future enhancements
16. References

---

## 1. Abstract

Edge detection is a basic image-processing step that finds places where brightness changes sharply. It is used
for object boundaries, measurement and as a first step of many vision pipelines. Because every pixel is processed in
the same way, the task is a classic candidate for GPU acceleration. The reference project for this capstone
(a Coursera GPU Programming Specialization submission) implements an edge-detection filter for images and video with
NVIDIA CUDA kernels, cuDNN convolutions and CUDA graphs.

The computer used for this project has Intel integrated graphics and no NVIDIA GPU, so CUDA code cannot run on it.
This project therefore keeps the structure and learning goals of the reference but is honest about hardware: it
provides (a) a from-scratch NumPy CPU implementation, (b) an optimised OpenCV CPU implementation, (c) an
experimental OpenCL path through OpenCV that is used **only** when the computer exposes a real OpenCL GPU, and
(d) a separate, unverified CUDA reference for NVIDIA machines. All numbers in this report are measured by the
included scripts; nothing is estimated or copied from other machines. On the machine that produced this report no GPU backend could run (OpenCV reports no usable OpenCL runtime (no OpenCL driver found, or this OpenCV build has no OpenCL support).), so the report makes no GPU performance claims.

## 2. Introduction

Graphics processors contain hundreds to thousands of simple cores and are good at applying the same small
computation to many data items at once. Image filters such as grayscale conversion, Gaussian smoothing and the Sobel
operator are "embarrassingly parallel": each output pixel depends only on a small neighbourhood of input pixels.
Video makes the performance question more important, because 25-60 frames must be processed every second.

The reference repository (see section 5) studies how much time different implementation choices save on an NVIDIA
GPU. This project reproduces the *application* (image and video edge detection with an inpainted edge overlay), the
*measurement methodology* (time per frame with and without file I/O) and the *project layout*, while replacing the
CUDA-only parts with what the available hardware can honestly support.

## 3. Problem statement

* Per-pixel filtering of images and video is computationally expensive on a CPU.
* GPU programming courses use CUDA, which requires an NVIDIA GPU. The student's PC has Intel graphics only.
* A project that simply claimed "GPU acceleration" while running on the CPU would be dishonest and useless as a
  measurement.

The problem is therefore: **build a complete, reproducible edge-detection application with real, labelled CPU
and (where possible) GPU execution, test it, measure it, and document exactly what runs on which processor.**

## 4. Objectives

1. Implement image loading, pre-processing, grayscale conversion, Gaussian filtering and Sobel edge detection.
2. Implement an edge overlay ("inpainting") onto the original image, similar in spirit to the reference project.
3. Process video files frame by frame.
4. Provide a CPU implementation written from scratch (NumPy) and an optimised CPU baseline (OpenCV).
5. Investigate GPU acceleration that is possible on Intel graphics (OpenCL) and implement it as an experimental,
   clearly labelled backend that never silently falls back to the CPU.
6. Preserve a CUDA reference component for NVIDIA hardware and label it unverified.
7. Measure execution time, throughput and memory, generate comparison tables and graphs, and verify correctness
   with automated tests and cross-backend image comparison.
8. Automate setup, execution, testing and report generation on Windows.

## 5. Existing system

The reference system is the GitHub repository *alex-n-braun/coursera_cuda_advanced_libraries*, the capstone of the
Coursera GPU Programming Specialization. According to its README it:

* detects edges with an operator based on Sobel and paints thicker edges into the original image;
* is written in C++/CUDA and uses NVIDIA cuDNN convolutions, custom CUDA kernels (type conversion, point-wise
  operations) and CUDA graphs;
* reads and writes images and videos (OpenCV for I/O, FreeImage listed as a dependency);
* was tested on Ubuntu 24.04, x86-64, CUDA 12.5, and builds with a Makefile;
* reports, for a 10 s 1280x720 25 fps clip, an improvement from about 42 ms to about 20 ms per frame including I/O,
  and from about 33 ms to under 6 ms for the GPU part, by reducing allocations, re-using cuDNN handles, caching
  and recording the work in a CUDA graph. (These are the original author's numbers on the author's hardware. They
  were **not** reproduced here.)

Limitations of the existing system for this project: it needs an NVIDIA GPU, cuDNN and the CUDA Toolkit, and it is
documented only for Linux. It cannot run on a PC with Intel graphics.

## 6. Proposed system

The proposed system keeps one pipeline definition and implements it for several **backends**, each labelled by
the processor that really executes it:

| Backend | Executes on | Status |
|---|---|---|
| `numpy-cpu` | CPU | Implemented and tested |
| `opencv-cpu` | CPU | Implemented and tested |
| `opencv-opencl` | GPU through OpenCL (e.g. Intel graphics) | Experimental; refuses to run unless a real OpenCL GPU is found |
| CUDA reference (`src/cuda_reference`) | NVIDIA GPU | Written, not compiled or run by the author |

Design rules: (1) a backend that cannot run reports why and is skipped; it is never emulated; (2) the benchmark
records unavailable backends as *skipped*; (3) every result file states the machine it was measured on.

Backends currently available on the machine that produced this report:

| Backend | Executes on | Status on this machine |
|---|---|---|
| numpy-cpu | CPU | measured |
| opencv-cpu | CPU | measured |
| opencv-opencl | GPU | **skipped** (see below) |

Backends that could not run on this machine. They were **not measured and not simulated**:

| Backend | Type | Why it was NOT measured |
|---|---|---|
| opencv-opencl | GPU | OpenCV reports no usable OpenCL runtime (no OpenCL driver found, or this OpenCV build has no OpenCL support). |

## 7. System architecture

```
                 +--------------------------+
 image / video ->|  image_io.py / video.py  |  (file I/O, byte-level so Windows paths work)
                 +------------+-------------+
                              |
                 +------------v-------------+
                 |    preprocessing.py      |  validate, resize, uint8 <-> float32
                 +------------+-------------+
                              |
        +---------------------+----------------------+
        |                     |                      |
+-------v--------+   +--------v---------+   +--------v-----------------+
| backend_numpy  |   | backend_opencv   |   | backend_opencv (UMat)    |
| numpy-cpu      |   | opencv-cpu       |   | opencv-opencl (GPU only) |
+-------+--------+   +--------+---------+   +--------+-----------------+
        +---------------------+----------------------+
                              |
                 +------------v-------------+
                 |  backends.py (registry)  |<--- gpu_info.py (honest hardware detection)
                 +------------+-------------+
                              |
        +---------------------+------------------------+
        |                     |                        |
  compare.py            benchmark.py             cli.py / scripts
  (metrics, montages)   timing.py, memory.py     (setup, run, test, results)
                        graphs.py -> report
```

Folder layout: `src/edge_detection` (Python package), `src/cuda_reference` + `include` (CUDA reference),
`tests`, `data`, `results`, `docs`, `scripts`, `bin` (CUDA executable output), `.vscode`.

## 8. Methodology

**Development.** The pipeline was defined once and implemented per backend. A hand-written NumPy version serves as
a readable specification; the OpenCV version is the optimised CPU baseline; the same OpenCV code run on `cv2.UMat`
objects is the OpenCL path.

**Verification.** Automated unit tests check each stage against known values (e.g. pure colours for grayscale, an
impulse for the Gaussian, step edges for Sobel) and against OpenCV. Backend outputs are also compared pixel by pixel
(section 11.3).

**Measurement.**
* Clock: `time.perf_counter()` (wall-clock, high resolution).
* Each case runs warm-up calls first (not counted), then repeated timed calls; the **median** is reported, plus mean,
  minimum and standard deviation.
* All backends receive the same image and the same parameters.
* For a GPU backend the timing includes uploading the image and downloading the result, because the CPU needs the
  result. Per-stage timings wait for the GPU queue to finish before reading the clock.
* Memory: peak Python/NumPy allocation per image via `tracemalloc`. This excludes GPU memory and may miss some native
  OpenCV allocations; it is a comparison aid, not a full memory profile.
* Video: every frame is read, processed and written; read, compute and write times are measured separately.

**Test images.** The sample image and video are synthetic (see `data/README.md`). Larger resolutions in the benchmark
are produced by resizing the sample image, so the content is identical across sizes.

## 9. Algorithms

All images are converted to `float32` in [0, 1] and processed as follows.

**1. Grayscale (ITU-R BT.601 luma, OpenCV BGR order)**

```
Y = 0.299 R + 0.587 G + 0.114 B
```

**2. Gaussian filter (separable, replicated borders).** One-dimensional weights `w[i] = exp(-x_i^2 / (2 sigma^2))`
with `x_i = i - (k-1)/2`, normalised to sum 1. A row pass and a column pass give the 2-D blur. Defaults: k = 5,
sigma = 1.0. The blur suppresses noise so that Sobel does not respond to it.

**3. Sobel operator.** Two 3x3 kernels estimate the horizontal and vertical derivative:

```
Gx = [-1 0 1; -2 0 2; -1 0 1] * I        Gy = [-1 -2 -1; 0 0 0; 1 2 1] * I
magnitude = sqrt(Gx^2 + Gy^2)
edge = clip(gain * magnitude, 0, 1)
```

**4. Edge thickening (inspired by the reference's repeated smoothing with an intensity limit).** Repeat
`thickness` times: `edge = min(1, boost * boxblur3x3(edge))`. Smoothing spreads each line to its neighbours and the
boost restores its brightness, so the result is a thicker line. Defaults: 2 rounds, boost 2.0.

**5. Overlay ("inpainting" the edges).**

```
output = image * (1 - edge) + colour * edge
```

with a solid colour (default yellow, BGR = (0, 255, 255)). Finally the result is converted back to `uint8`.

**Difference to the reference.** The reference also applies a convolution that removes intensity in flat regions, an
intensity cut-off, and writes RGBA output with an alpha channel. Those steps are not reproduced; the steps above are
a simplified, clearly documented approximation of the same idea.

## 10. Implementation details

* **Language and libraries:** Python 3.12, NumPy, OpenCV (`opencv-python`), Matplotlib. Nothing else is required.
* **`backend_numpy.py`:** `correlate2d` adds one shifted copy of the (edge-padded) image per kernel tap. This is fast
  because each addition is a vectorised array operation. Gaussian, Sobel and the box blur are built on it.
* **`backend_opencv.py`:** one function, `run_opencv_pipeline`, is written only with OpenCV calls that accept both
  NumPy arrays and `cv2.UMat`. With NumPy arrays it runs OpenCV's CPU code. With `UMat` it uses OpenCV's
  "transparent API", which runs OpenCL kernels on the default OpenCL device.
* **Honest GPU detection (`gpu_info.py`):** the GPU backend is available only if OpenCV has OpenCL, OpenCL is
  enabled and the default device type is GPU. A CPU-type OpenCL device is never reported as a GPU. OpenCV does not say
  which device ran each individual call, so "GPU" means "the device OpenCV was told to use is a GPU", not a
  per-operation proof.
* **Windows details:** images are read and written as raw bytes (`np.fromfile` + `cv2.imdecode`) because
  `cv2.imread` fails on non-ASCII Windows paths; console output is ASCII-only; PowerShell scripts check exit codes
  explicitly and need no change of the execution policy (the `.bat` files start PowerShell with `-ExecutionPolicy Bypass`
  for that single run only).
* **Testing:** more than 70 `unittest` cases in `tests/`, run by `scripts/run_tests.py`, which also saves the log.
* **CUDA reference:** `src/cuda_reference` + `include/edge_cuda.h`, for NVIDIA machines. Unverified.

## 11. Results

All measurements in this report were produced by `scripts/generate_results.py` on **Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39** (processor: x86_64, 1 logical CPUs, Python 3.12.3, NumPy 2.5.4, OpenCV 5.0.0) at 2026-12-02T12:09:51. They describe that machine only. To obtain numbers for your own PC run `run_all.bat`, which regenerates this report.  
> **WARNING: these numbers come from a Linux test machine used while the project was being built, NOT from a Windows PC. Run `run_all.bat` on your own computer to replace them with your own measurements before you use this report for anything.**

### 11.1 Test results

Run at 2026-12-02T12:09:50: **72 tests, 0 failures, 0 errors, 1 skipped** -> PASSED. Full log: `results/test_results.txt`.

Skipped tests (not failures):

* `test_real_gpu_output_matches_cpu (tests.test_gpu_availability.GpuAvailabilityTests.test_real_gpu_output_matches_cpu)` - No OpenCL GPU on this machine

Covered areas: image loading, pre-processing, grayscale conversion, Gaussian filtering, Sobel edge detection, video processing, CPU performance tooling, GPU availability detection.

### 11.2 Visual results

Stages of the pipeline on the sample image (computed by `numpy-cpu`):

![Pipeline stages](../results/images/pipeline_montage.png)

Input, edge map and overlay for each backend that ran are in `results/images/` (`comparison_<backend>.png`).

### 11.3 Do the backends agree?

Pixel comparison of every backend against the first backend (values in grey levels, 0-255):

| Reference | Compared backend | Overlay: max diff | Overlay: mean abs diff | Overlay: PSNR (dB) | Overlay: % pixels identical | Edge map: max diff |
|---|---|---:|---:|---:|---:|---:|
| numpy-cpu | opencv-cpu | 1 | 0.00003 | 94.0 | 99.997 | 1 |

### 11.4 Execution time per image

| Resolution | Backend | Type | Median (ms) | Mean (ms) | Min (ms) | Std (ms) | Mpixel/s | Peak traced memory (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 320x240 | numpy-cpu | CPU | 3.10 | 3.09 | 3.03 | 0.04 | 24.8 | 4.7 |
| 320x240 | opencv-cpu | CPU | 1.48 | 1.47 | 1.40 | 0.04 | 52.0 | 6.2 |
| 640x480 | numpy-cpu | CPU | 21.45 | 21.51 | 21.35 | 0.17 | 14.3 | 18.8 |
| 640x480 | opencv-cpu | CPU | 6.65 | 6.63 | 6.49 | 0.11 | 46.2 | 24.6 |
| 1280x720 | numpy-cpu | CPU | 82.90 | 82.77 | 80.54 | 1.13 | 11.1 | 56.3 |
| 1280x720 | opencv-cpu | CPU | 37.65 | 37.79 | 37.09 | 0.44 | 24.5 | 73.8 |
| 1920x1080 | numpy-cpu | CPU | 176.67 | 177.47 | 174.08 | 2.80 | 11.7 | 126.6 |
| 1920x1080 | opencv-cpu | CPU | 80.60 | 84.49 | 76.87 | 8.53 | 25.7 | 166.1 |

![Time vs resolution](../results/graphs/time_vs_resolution.png)

### 11.5 Speed-up

| Resolution | Backend | Type | Speed-up vs numpy-cpu |
|---|---|---|---:|
| 320x240 | opencv-cpu | CPU | 2.10x |
| 640x480 | opencv-cpu | CPU | 3.23x |
| 1280x720 | opencv-cpu | CPU | 2.20x |
| 1920x1080 | opencv-cpu | CPU | 2.19x |

![Speed-up](../results/graphs/speedup_vs_numpy.png)

### 11.6 Where the time goes (per pipeline stage)

| Stage | numpy-cpu (ms) | opencv-cpu (ms) |
|---|---:|---:|
| convert_to_float | 3.06 | 2.77 |
| grayscale | 4.47 | 1.04 |
| gaussian | 12.30 | 0.99 |
| sobel | 17.15 | 6.48 |
| thicken | 18.12 | 4.97 |
| overlay | 14.26 | 17.45 |
| convert_to_uint8 | 8.58 | 1.44 |

![Stage profile](../results/graphs/stage_profile.png)

### 11.7 Video processing

| Backend | Type | Frames | Size | Read (ms/frame) | Compute (ms/frame) | Write (ms/frame) | Total incl. I/O (ms/frame) | FPS incl. I/O | FPS compute only |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| numpy-cpu | CPU | 45 | 640x360 | 0.57 | 11.03 | 1.26 | 12.87 | 77.7 | 90.7 |
| opencv-cpu | CPU | 45 | 640x360 | 0.52 | 3.79 | 1.30 | 5.62 | 178.1 | 263.9 |

![Video fps](../results/graphs/video_fps.png)

### 11.8 Memory

![Memory](../results/graphs/memory_peak.png)

The memory numbers are in the "Peak traced memory" column of the table in 11.4.

### 11.9 Machine used

| Item | Value |
|---|---|
| Date/time of measurement | 2026-12-02T12:09:51 |
| Operating system | Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39 |
| Processor | x86_64 |
| Logical CPUs | 1 |
| Python | 3.12.3 |
| NumPy | 2.5.4 |
| OpenCV | 5.0.0 |
| Repeats / warm-up | 7 / 2 |
| Process peak memory at end of run (MB) | 315 |

**Hardware / GPU detection on the measured machine**

* Video controllers reported by the OS: none listed (not Windows or query failed)
* NVIDIA CUDA: not available - No NVIDIA GPU detected (nvidia-smi not found or reported no device).
* OpenCL via OpenCV: device = None, type = None, real GPU = False - OpenCV reports no usable OpenCL runtime (no OpenCL driver found, or this OpenCV build has no OpenCL support).

## 12. Performance analysis

* **Fastest at 1920x1080:** `opencv-cpu` (CPU), median 80.60 ms per image (25.7 Mpixel/s).
* **Hand-written NumPy vs OpenCV on the CPU:** `opencv-cpu` was 2.2x faster than `numpy-cpu` at 1920x1080. Both run on the CPU. A likely (not separately measured) reason is that OpenCV's native filters are fused and optimised, while NumPy runs one whole-array operation at a time.
* **Scaling of `numpy-cpu`:** pixels grew 27.0x from 320x240 to 1920x1080, time grew 57.1x - worse than linear (possible causes, not investigated here: cache misses and memory allocation cost at large sizes).
* **Scaling of `opencv-cpu`:** pixels grew 27.0x from 320x240 to 1920x1080, time grew 54.6x - worse than linear (possible causes, not investigated here: cache misses and memory allocation cost at large sizes).
* **Stage costs in `numpy-cpu` (1280x720):** `thicken` took the largest share, 18.12 ms = 23% of the staged total of 77.95 ms.
* **Stage costs in `opencv-cpu` (1280x720):** `overlay` took the largest share, 17.45 ms = 50% of the staged total of 35.14 ms.
* **Video, `numpy-cpu`:** 77.7 fps including file I/O, 90.7 fps counting compute only; reading and writing took 1.83 of 12.87 ms per frame (14%). Source video: 30 fps, so real-time playback speed is reached.
* **Video, `opencv-cpu`:** 178.1 fps including file I/O, 263.9 fps counting compute only; reading and writing took 1.82 of 5.62 ms per frame (32%). Source video: 30 fps, so real-time playback speed is reached.
* **Measurement noise:** the largest relative spread was 11% of the median (`opencv-cpu` at 1920x1080). Differences smaller than this should not be over-interpreted.
* **Peak traced memory at 1920x1080:** `numpy-cpu` 126.6 MB, `opencv-cpu` 166.1 MB (Python/NumPy allocations only).
* **GPU:** no GPU backend could run on this machine, therefore **no GPU performance is reported** (opencv-opencl: OpenCV reports no usable OpenCL runtime (no OpenCL driver found, or this OpenCV build has no OpenCL support)).

## 13. Limitations

* **No CUDA, cuDNN or CUDA graphs were run.** The PC has no NVIDIA GPU, so the central technologies of the
  reference project could not be exercised or measured.
* **The OpenCL GPU path is experimental.** It depends on the graphics driver. OpenCV's transparent API may execute
  some operations on the CPU, and it does not report the executing device per call. If the GPU backend is listed as
  skipped in this report, no GPU measurement exists.
* **The CUDA reference is untested** (never compiled with `nvcc`, never run).
* **Small images may not benefit from a GPU:** transfer and launch overheads are fixed costs.
* **Synthetic test data.** Results on photographs may differ slightly in content, not in the amount of work per pixel.
* **Memory figures are Python-side only** and exclude GPU memory.
* **Timing noise.** Wall-clock timings on a desktop OS vary with background load, thermal throttling and power
  settings; see the standard deviation columns.
* **Simplified algorithm** compared to the reference (section 9).
* **Video:** MJPG `.avi` output is used for portability (large files); paths for videos should be ASCII-only.
* The report's numbers apply only to the machine named in section 11.9.

## 14. Conclusion

On the measured machine, `opencv-cpu` (CPU) was the fastest backend at 1920x1080 (80.6 ms per image), compared with 176.7 ms for `numpy-cpu`. All measured backends produced the same result to within 1 grey level(s) out of 255, which supports the correctness of the implementations. No GPU backend could be measured on this machine, so no GPU speed-up is claimed. The main learning objectives of the reference project that need NVIDIA hardware (cuDNN, CUDA graphs) were not achievable here and are documented as such.

The project delivers a complete, tested and documented edge-detection application whose GPU claims are limited to what
was actually measured. It also shows an important engineering lesson: hardware determines which GPU technology can
be used, and results must always state where the code actually ran.

## 15. Future enhancements

1. Run the CUDA reference on an NVIDIA machine, fix any compile issues, and compare against the CPU backends.
2. Write explicit OpenCL kernels (for example with PyOpenCL or C++ OpenCL) so that GPU use is guaranteed rather than
   delegated to OpenCV's transparent API, and so each kernel can be timed individually.
3. Try Intel's oneAPI/SYCL toolchain for Intel GPUs.
4. Add the reference's remaining steps (flat-region suppression, RGBA output) and a Canny edge detector for comparison.
5. Reduce transfers for video (keep frames on the device, batch frames, overlap I/O with compute using threads).
6. Add SSIM and edge-map F-scores against a ground-truth dataset.
7. Profile with vendor tools (Intel GPU tools or NVIDIA Nsight) for kernel-level insight.

## 16. References

1. A. N. Braun, *coursera_cuda_advanced_libraries*, GitHub repository (GPL-3.0), https://github.com/alex-n-braun/coursera_cuda_advanced_libraries
2. Coursera, *GPU Programming Specialization*, https://www.coursera.org/specializations/gpu-programming
3. I. Sobel and G. Feldman, "A 3x3 Isotropic Gradient Operator for Image Processing", presented at the Stanford Artificial Intelligence Project (SAIL), 1968.
4. J. Canny, "A Computational Approach to Edge Detection", IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6), 679-698, 1986.
5. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, Pearson.
6. D. B. Kirk and W.-m. W. Hwu, *Programming Massively Parallel Processors: A Hands-on Approach*, Morgan Kaufmann.
7. C. R. Harris et al., "Array programming with NumPy", Nature 585, 357-362, 2020.
8. J. D. Hunter, "Matplotlib: A 2D Graphics Environment", Computing in Science & Engineering 9(3), 90-95, 2007.
9. OpenCV documentation (including the Transparent API / `UMat`), https://opencv.org/
10. NVIDIA, *CUDA C++ Programming Guide* and *cuDNN documentation*, https://docs.nvidia.com/
11. Khronos Group, *The OpenCL Specification*, https://www.khronos.org/opencl/
