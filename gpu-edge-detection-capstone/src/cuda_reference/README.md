# CUDA reference component (NVIDIA GPUs only) - UNVERIFIED

| Item | Status |
|---|---|
| Runs on Intel graphics | **No. CUDA only runs on NVIDIA GPUs.** |
| Compiled with `nvcc` by the author | **No** (no NVIDIA GPU / CUDA Toolkit on the development PC) |
| Run on a GPU by the author | **No** |
| Checked | `edge_kernels.cu` was syntax-checked as plain C++ with stand-in CUDA declarations. `edge_cuda_main.cpp` was not checked at all. |

## What this is
A small CUDA implementation of the same pipeline as the Python backends
(grayscale -> 5x5 Gaussian -> Sobel -> edge thickening -> overlay).
It was written from scratch for this project. It does **not** contain code from the reference
repository, which is licensed GPL-3.0 and is built on cuDNN and CUDA graphs.

## What is NOT reproduced from the reference repository
* cuDNN convolution wrappers (`Convolution`, `GpuSession`)
* CUDA graph capture for video
* The reference's extra kernels (`pointwiseHalo`, `setChannel`, RGBA output, "delete" convolution)

The original, complete implementation is here:
https://github.com/alex-n-braun/coursera_cuda_advanced_libraries

## How to build (only on a machine with an NVIDIA GPU)
Linux / WSL with the NVIDIA driver, CUDA Toolkit and `libopencv-dev` installed:

    make cuda
    make run-cuda

Expect to fix small compile errors on the first attempt: the code has never been through `nvcc`.
Please do not report CUDA results from this folder in your capstone unless you built and ran it yourself.
