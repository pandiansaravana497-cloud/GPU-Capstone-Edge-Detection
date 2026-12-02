// Declarations for the CUDA reference implementation.
// STATUS: NOT COMPILED WITH nvcc AND NOT RUN ON A GPU by the author of this project
// (the development PC has no NVIDIA GPU). See src/cuda_reference/README.md.
#ifndef EDGE_CUDA_H
#define EDGE_CUDA_H

struct EdgeParams {
    float sigma = 1.0f;       // Gaussian sigma (the CUDA reference always uses a 5x5 kernel)
    float gain = 1.0f;        // Sobel magnitude multiplier
    int thickness = 2;        // number of smooth+boost+clamp rounds
    float boost = 2.0f;       // brightness multiplier per round
    float color_bgr[3] = {0.0f, 255.0f, 255.0f};  // overlay colour, 0..255
};

// Number of CUDA-capable devices (0 if none or if the driver is missing).
int cuda_device_count();

// Name of CUDA device 0 (empty string if none).
const char* cuda_device_name();

// Runs the whole pipeline on the GPU. Input/outputs are host buffers:
//   h_bgr      : w*h*3 bytes, interleaved BGR
//   h_overlay  : w*h*3 bytes, output image with edges painted on
//   h_edges    : w*h   bytes, output edge map
// Returns elapsed GPU time in milliseconds (host->device copy + kernels + device->host copy),
// measured with CUDA events, or a negative value on error.
float run_edge_pipeline_cuda(const unsigned char* h_bgr, unsigned char* h_overlay, unsigned char* h_edges,
                             int w, int h, const EdgeParams& params);

#endif  // EDGE_CUDA_H
