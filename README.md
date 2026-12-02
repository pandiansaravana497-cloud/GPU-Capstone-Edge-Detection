# GPU-Accelerated Image and Video Edge Detection

![Python](https://img.shields.io/badge/Python-3.x-blue)
![CUDA](https://img.shields.io/badge/CUDA-Optional-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-orange)
![Project](https://img.shields.io/badge/Project-GPU%20Capstone-purple)

## 1. Project Overview

This project implements an image and video edge-detection system using multiple processing backends, including NumPy, OpenCV, and an optional CUDA-based implementation.

The main objective is to study image-processing performance, compare CPU and GPU approaches, and evaluate processing speed, memory usage, and output agreement.

The project uses edge-detection techniques such as grayscale conversion, Gaussian filtering, and Sobel edge detection.

## 2. Project Objectives

- Implement image edge detection.
- Process images and videos.
- Compare NumPy and OpenCV CPU implementations.
- Explore CUDA-based GPU acceleration.
- Measure execution time and memory usage.
- Generate benchmark reports and comparison graphs.
- Perform automated testing.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical image processing |
| OpenCV | Image and video processing |
| CUDA C++ | GPU implementation reference |
| Matplotlib | Benchmark visualization |
| Pytest | Automated testing |
| PowerShell | Project automation |

## 4. Project Structure

```text
gpu-edge-detection-capstone/
│
├── .vscode/
├── bin/
├── data/
│   ├── sample_image.png
│   └── sample_video.avi
│
├── docs/
│   ├── CAPSTONE_REPORT.md
│   ├── HARDWARE_COMPATIBILITY.md
│   ├── REQUIREMENTS_CHECKLIST.md
│   └── report_template.md
│
├── include/
│   └── edge_cuda.h
│
├── results/
│   ├── graphs/
│   ├── images/
│   ├── backend_agreement.json
│   ├── benchmark_results.json
│   ├── gpu_report.json
│   └── test_summary.json
│
├── scripts/
│   ├── generate_data.py
│   ├── generate_results.py
│   ├── make_report.py
│   ├── run_all.ps1
│   ├── run_tests.py
│   └── setup.ps1
│
├── src/
│   ├── cuda_reference/
│   └── edge_detection/
│
├── tests/
│   ├── test_gaussian.py
│   ├── test_grayscale.py
│   ├── test_sobel.py
│   ├── test_video.py
│   └── ...
│
├── requirements.txt
├── project_config.json
├── Makefile
├── setup.bat
├── run.bat
├── run_all.bat
├── test.bat
└── README.md
```

## 5. Installation

### Requirements

- Windows / Linux
- Python 3.x
- pip
- Git
- NumPy
- OpenCV

For CUDA execution, compatible NVIDIA hardware, NVIDIA drivers, and the required CUDA development environment are needed.

**Step 1: Clone the repository**

```bash
git clone https://github.com/pandiansaravana497-cloud/GPU-Capstone-Edge-Detection.git
```

**Step 2: Enter the project directory**

```bash
cd GPU-Capstone-Edge-Detection/gpu-edge-detection-capstone
```

**Step 3: Create a virtual environment**

```bash
python -m venv .venv
```

**Step 4: Activate the environment**

Windows:

```powershell
.venv\Scripts\activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

## 6. Running the Project

The repository includes Windows batch and PowerShell scripts.

Run the setup script:

```powershell
.\setup.bat
```

Run the project:

```powershell
.\run.bat
```

Run all available project workflows:

```powershell
.\run_all.bat
```

Run tests:

```powershell
.\test.bat
```

The exact workflows depend on the project configuration and available hardware.

## 7. Example Edge Detection Outputs

The system generates edge-detection images and comparison results.

### Original and processed images

| Original image | NumPy CPU edge detection |
|---|---|
| `data/sample_image.png` | `results/images/numpy-cpu_edges.png` |

### OpenCV output

`results/images/opencv-cpu_edges.png`

### Comparison output

`results/images/comparison_numpy-cpu.png`

`results/images/comparison_opencv-cpu.png`

### Pipeline visualization

`results/images/pipeline_montage.png`

These generated images can be opened directly from the `results/images/` directory.

## 8. Example Terminal Output

The following illustrates the type of information produced by an edge-detection run. Exact timings and messages depend on the execution environment.

```text
========================================
 GPU EDGE DETECTION CAPSTONE
========================================

Loading input image...
Converting image to grayscale...
Applying Gaussian filtering...
Performing Sobel edge detection...

Available backends:
1. NumPy CPU
2. OpenCV CPU
3. CUDA (when supported)

Processing completed.

Output images saved successfully.
========================================
```

## 9. Benchmarking and Performance Analysis

The project includes benchmark results for evaluating processing performance.

Generated benchmark files:

```text
results/
│
├── benchmark_image.csv
├── benchmark_video.csv
├── benchmark_stages.csv
├── benchmark_results.json
├── backend_agreement.json
└── gpu_report.json
```

### Benchmark graphs

The project generates the following visualizations:

1. Speedup vs NumPy
2. Time vs Resolution
3. Memory Peak
4. Stage Profile
5. Video FPS

These graphs help analyze processing performance across different implementations.

## 10. Automated Testing

The project includes automated tests for:

- Grayscale conversion
- Gaussian filtering
- Sobel edge detection
- Image loading
- Image preprocessing
- Video processing
- GPU availability
- CPU performance

Run the tests:

```powershell
python scripts/run_tests.py
```

Test results are stored in the `results/` directory.

## 11. Hardware Compatibility

The project provides CPU-based implementations and an optional CUDA reference implementation.

**Important:** CUDA acceleration requires compatible NVIDIA GPU hardware. Systems with Intel integrated graphics can run the CPU implementations, but cannot execute NVIDIA CUDA kernels directly.

Refer to:

`docs/HARDWARE_COMPATIBILITY.md`

for additional hardware details.

## 12. Results and Reports

The project generates:

- Processed edge-detection images
- Backend comparison images
- Image and video benchmark results
- Performance graphs
- GPU information reports
- Automated test summaries

The detailed capstone report is available at:

`docs/CAPSTONE_REPORT.md`

## 13. Future Improvements

- Optimize CUDA kernel performance.
- Support additional edge-detection algorithms.
- Improve GPU memory management.
- Add real-time video processing.
- Compare performance across different GPU architectures.
- Develop a graphical user interface.

## 14. Conclusion

This project demonstrates an image and video edge-detection pipeline with multiple processing backends.

It provides a framework for understanding image-processing algorithms, CPU and GPU implementation differences, performance benchmarking, and automated testing.

The project also highlights hardware compatibility considerations when implementing GPU-accelerated computing applications.

---

**Project:** GPU-Accelerated Image and Video Edge Detection  
**Category:** GPU Computing / Computer Vision  
**Repository:** [GPU-Capstone-Edge-Detection](https://github.com/pandiansaravana497-cloud/GPU-Capstone-Edge-Detection)
