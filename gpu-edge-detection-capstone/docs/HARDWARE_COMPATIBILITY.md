# Hardware compatibility - what runs on an Intel-graphics PC

Your PC: Windows 11, Intel(R) Graphics, **no NVIDIA GPU**, Python 3.12.10, no Colab/Kaggle.

## 1. Which parts of the reference project are NVIDIA CUDA-specific?

| Component | Needs NVIDIA? | Why |
|---|---|---|
| CUDA kernels (`.cu` files, `nvcc`) | Yes | CUDA is NVIDIA's proprietary platform; it only targets NVIDIA GPUs |
| cuDNN convolutions | Yes | cuDNN is NVIDIA's library built on CUDA |
| CUDA graphs | Yes | A CUDA runtime feature |
| `cudaMalloc` / `cudaMemcpy` memory handling | Yes | CUDA runtime API |
| NVIDIA profilers (Nsight) | Yes | Vendor tools |
| OpenCV image/video I/O, Sobel/Gaussian maths, timing, Makefile structure | **No** | Portable C++/Python |

**Intel graphics cannot run CUDA, cuDNN or CUDA graphs.** No setting, driver or package changes that. Translation layers
that claim to run CUDA on other GPUs are not part of this project and were not tested.

## 2. Options investigated for Intel graphics

| Option | Works on Intel GPU? | Used here? | Notes |
|---|---|---|---|
| **OpenCL through OpenCV (`cv2.UMat`)** | Usually yes, if the Intel graphics driver provides an OpenCL runtime | **Yes - experimental** (`opencv-opencl`) | Needs no extra package. OpenCV decides per operation what runs on the device. Run `python -m edge_detection info` to see whether your PC exposes an OpenCL GPU |
| PyOpenCL with hand-written OpenCL kernels | Yes, same driver requirement | No | Best next step for guaranteed GPU execution and per-kernel timing; extra package and more code that could not be tested here |
| Intel oneAPI / SYCL (DPC++) | Yes | No | Needs a C++ toolchain and the oneAPI toolkit; larger setup than this beginner project warrants |
| DirectX / DirectML | Yes | No | Aimed at machine-learning inference, not classic image filters |
| CuPy / Numba-CUDA / PyTorch-CUDA | **No** | No | CUDA-based, NVIDIA only |
| CUDA in WSL2 or in the cloud | **No** (needs NVIDIA) | No | You cannot use Colab/Kaggle; WSL2 does not add CUDA to Intel graphics |

## 3. What this means for your capstone

* The **working** deliverables are CPU implementations (`numpy-cpu`, `opencv-cpu`).
* The **experimental** GPU deliverable is `opencv-opencl`. It runs only if `python -m edge_detection info` shows
  `GPU=True`. If it does not, the program refuses to run it and the report lists it as *skipped*.
* The **unsupported** deliverable is the CUDA reference in `src/cuda_reference/`. It is unverified and needs an NVIDIA GPU.
* If your Coursera capstone rubric requires evidence of CUDA/cuDNN execution on an NVIDIA GPU, **this project cannot
  provide it on your PC**. You would need access to an NVIDIA machine (a friend's PC, a lab, a university or cloud
  machine). Ask the course staff / discussion forum which alternatives they accept, and be transparent about what
  was run where.

## 4. How "genuine GPU execution" is decided in the code

`gpu_info.opencl_status()` reports `is_gpu = True` only when **all** of these hold:

1. OpenCV was built with OpenCL and finds an OpenCL runtime (`cv2.ocl.haveOpenCL()`),
2. OpenCL is enabled (`cv2.ocl.useOpenCL()`),
3. the default OpenCL device has type GPU.

An OpenCL device of type CPU is never labelled a GPU. If the check fails, `opencv-opencl` raises an error instead of
quietly using the CPU, and benchmarks skip it. Limit: OpenCV does not tell which device executed each individual
call, so this is a strong indication, not a mathematical proof of GPU execution. For stronger evidence, watch the
Intel GPU engine in Windows Task Manager (Performance -> GPU) while the benchmark runs.
