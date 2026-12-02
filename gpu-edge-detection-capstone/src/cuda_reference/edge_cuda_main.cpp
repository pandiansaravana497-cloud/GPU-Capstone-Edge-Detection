// Command line program for the CUDA reference implementation.
// STATUS: NOT COMPILED, NOT RUN (no NVIDIA GPU on the development machine). See README.md.
// Usage: bin/edge_cuda_reference --input data/sample_image.png --output results/cuda_output.png [--repeat 10]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "edge_cuda.h"

int main(int argc, char** argv) {
    std::string input = "data/sample_image.png";
    std::string output = "results/cuda_output.png";
    int repeat = 10;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!std::strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!std::strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "Unknown argument: %s\n", argv[i]); return 1; }
    }
    if (cuda_device_count() == 0) {
        std::fprintf(stderr, "No CUDA-capable NVIDIA GPU found. This program cannot run on this machine.\n");
        return 2;
    }
    cv::Mat img = cv::imread(input, cv::IMREAD_COLOR);
    if (img.empty()) { std::fprintf(stderr, "Could not read %s\n", input.c_str()); return 1; }
    if (!img.isContinuous()) img = img.clone();

    cv::Mat overlay(img.rows, img.cols, CV_8UC3);
    cv::Mat edges(img.rows, img.cols, CV_8UC1);
    EdgeParams params;
    std::printf("Device : %s [NVIDIA GPU, CUDA]\n", cuda_device_name());
    std::printf("Input  : %s (%dx%d)\n", input.c_str(), img.cols, img.rows);

    std::vector<float> times;
    for (int r = 0; r < repeat + 1; ++r) {   // first run is a warm-up and is not counted
        float ms = run_edge_pipeline_cuda(img.data, overlay.data, edges.data, img.cols, img.rows, params);
        if (ms < 0) return 3;
        if (r > 0) times.push_back(ms);
    }
    float total = 0.0f;
    for (float t : times) total += t;
    std::printf("Mean GPU time incl. copies: %.3f ms over %zu runs\n", times.empty() ? 0.0f : total / times.size(),
                times.size());
    cv::imwrite(output, overlay);
    std::printf("Wrote  : %s\n", output.c_str());
    return 0;
}
