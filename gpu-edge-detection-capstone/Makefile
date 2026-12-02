# Makefile - for the CUDA reference component and a few shortcuts (Linux, WSL, or Windows with make).
# Windows beginners: you do NOT need this file. Use setup.bat / run_all.bat instead.
#
# CUDA targets require an NVIDIA GPU, the CUDA Toolkit (nvcc) and OpenCV development files.
# They were NOT compiled or run by the project author (no NVIDIA GPU available).

SRC_DIR = src/cuda_reference
INCLUDE_DIR = include
BIN_DIR = bin
DATA_DIR = data
PYTHON ?= python3

NVCC ?= nvcc
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)
TARGET = $(BIN_DIR)/edge_cuda_reference

.PHONY: all cuda run-cuda test run results info clean help

all: help

cuda: $(TARGET)

$(TARGET): $(SRC_DIR)/edge_kernels.cu $(SRC_DIR)/edge_cuda_main.cpp $(INCLUDE_DIR)/edge_cuda.h
	mkdir -p $(BIN_DIR)
	$(NVCC) -O2 -std=c++17 -I$(INCLUDE_DIR) $(OPENCV_CFLAGS) $(SRC_DIR)/edge_kernels.cu $(SRC_DIR)/edge_cuda_main.cpp -o $(TARGET) $(OPENCV_LIBS)

run-cuda: $(TARGET)
	./$(TARGET) --input $(DATA_DIR)/sample_image.png --output results/cuda_output.png

test:
	PYTHONPATH=src $(PYTHON) scripts/run_tests.py

run:
	PYTHONPATH=src $(PYTHON) -m edge_detection make-data
	PYTHONPATH=src $(PYTHON) -m edge_detection image
	PYTHONPATH=src $(PYTHON) -m edge_detection video

results:
	PYTHONPATH=src $(PYTHON) scripts/generate_results.py

info:
	PYTHONPATH=src $(PYTHON) -m edge_detection info

clean:
	rm -rf $(BIN_DIR)/edge_cuda_reference

help:
	@echo "Available make commands:"
	@echo "  make info      - Show which GPU / backends are available on this machine"
	@echo "  make test      - Run the test suite"
	@echo "  make run       - Process the sample image and video (CPU)"
	@echo "  make results   - Benchmarks, graphs and the report"
	@echo "  make cuda      - Build the CUDA reference (needs NVIDIA GPU + nvcc; untested)"
	@echo "  make run-cuda  - Run the CUDA reference"
	@echo "  make clean     - Remove the CUDA executable"
