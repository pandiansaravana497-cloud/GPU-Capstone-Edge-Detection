// CUDA reference implementation of the same pipeline as the Python backends:
//   BGR uint8 -> grayscale -> 5x5 Gaussian -> Sobel magnitude -> thickening -> overlay.
//
// STATUS: written from scratch for this project (NOT copied from the GPL-3.0 reference
// repository). It has NOT been compiled with nvcc and NOT run on a GPU by the author,
// because the development machine has no NVIDIA GPU. Only a C++ syntax check with stand-in
// CUDA declarations was performed. Treat it as unverified until you build and test it
// on an NVIDIA machine (see README.md, "CUDA reference").

#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "edge_cuda.h"

#define CUDA_OK(call)                                                              \
    do {                                                                           \
        cudaError_t err__ = (call);                                                \
        if (err__ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",                     \
                         cudaGetErrorString(err__), __FILE__, __LINE__);           \
            return -1.0f;                                                          \
        }                                                                          \
    } while (0)

namespace {

__constant__ float c_gauss[25];  // 5x5 Gaussian weights

__device__ inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__global__ void k_gray(const unsigned char* bgr, float* gray, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = (y * w + x) * 3;
    gray[y * w + x] = (0.114f * bgr[i] + 0.587f * bgr[i + 1] + 0.299f * bgr[i + 2]) * (1.0f / 255.0f);
}

__global__ void k_gauss5(const float* in, float* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int j = -2; j <= 2; ++j) {
        int yy = clampi(y + j, 0, h - 1);
        for (int i = -2; i <= 2; ++i) {
            int xx = clampi(x + i, 0, w - 1);
            acc += c_gauss[(j + 2) * 5 + (i + 2)] * in[yy * w + xx];
        }
    }
    out[y * w + x] = acc;
}

__global__ void k_sobel(const float* in, float* out, int w, int h, float gain) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int xm = clampi(x - 1, 0, w - 1), xp = clampi(x + 1, 0, w - 1);
    int ym = clampi(y - 1, 0, h - 1), yp = clampi(y + 1, 0, h - 1);
    float a = in[ym * w + xm], b = in[ym * w + x], c = in[ym * w + xp];
    float d = in[y * w + xm],                       f = in[y * w + xp];
    float g = in[yp * w + xm], hh = in[yp * w + x], i2 = in[yp * w + xp];
    float gx = (c + 2.0f * f + i2) - (a + 2.0f * d + g);
    float gy = (g + 2.0f * hh + i2) - (a + 2.0f * b + c);
    float m = sqrtf(gx * gx + gy * gy) * gain;
    out[y * w + x] = m > 1.0f ? 1.0f : m;
}

__global__ void k_thicken(const float* in, float* out, int w, int h, float boost) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        int yy = clampi(y + j, 0, h - 1);
        for (int i = -1; i <= 1; ++i) {
            int xx = clampi(x + i, 0, w - 1);
            acc += in[yy * w + xx];
        }
    }
    float v = (acc / 9.0f) * boost;
    out[y * w + x] = v > 1.0f ? 1.0f : v;
}

__global__ void k_overlay(const unsigned char* bgr, const float* edges, unsigned char* out_bgr,
                          unsigned char* out_edges, int w, int h, float cb, float cg, float cr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int p = y * w + x;
    float e = edges[p];
    float col[3] = {cb, cg, cr};
    for (int c = 0; c < 3; ++c) {
        float v = bgr[p * 3 + c] * (1.0f - e) + col[c] * e;
        v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
        out_bgr[p * 3 + c] = static_cast<unsigned char>(v + 0.5f);
    }
    float ev = e * 255.0f + 0.5f;
    out_edges[p] = static_cast<unsigned char>(ev > 255.0f ? 255.0f : ev);
}

}  // namespace

int cuda_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

const char* cuda_device_name() {
    static cudaDeviceProp prop;
    if (cuda_device_count() == 0) return "";
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "";
    return prop.name;
}

float run_edge_pipeline_cuda(const unsigned char* h_bgr, unsigned char* h_overlay, unsigned char* h_edges,
                             int w, int h, const EdgeParams& params) {
    if (cuda_device_count() == 0) {
        std::fprintf(stderr, "No CUDA device available.\n");
        return -1.0f;
    }
    // Gaussian weights (normalised) -> constant memory.
    std::vector<float> weights(25);
    float sum = 0.0f;
    for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 5; ++i) {
            float dx = static_cast<float>(i - 2), dy = static_cast<float>(j - 2);
            float v = std::exp(-(dx * dx + dy * dy) / (2.0f * params.sigma * params.sigma));
            weights[j * 5 + i] = v;
            sum += v;
        }
    for (float& v : weights) v /= sum;

    const size_t npix = static_cast<size_t>(w) * h;
    unsigned char *d_bgr = nullptr, *d_out = nullptr, *d_edges_u8 = nullptr;
    float *d_a = nullptr, *d_b = nullptr;
    cudaEvent_t t0, t1;
    CUDA_OK(cudaEventCreate(&t0));
    CUDA_OK(cudaEventCreate(&t1));
    CUDA_OK(cudaMalloc(&d_bgr, npix * 3));
    CUDA_OK(cudaMalloc(&d_out, npix * 3));
    CUDA_OK(cudaMalloc(&d_edges_u8, npix));
    CUDA_OK(cudaMalloc(&d_a, npix * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_b, npix * sizeof(float)));
    CUDA_OK(cudaMemcpyToSymbol(c_gauss, weights.data(), sizeof(float) * 25));

    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

    CUDA_OK(cudaEventRecord(t0));
    CUDA_OK(cudaMemcpy(d_bgr, h_bgr, npix * 3, cudaMemcpyHostToDevice));
    k_gray<<<grid, block>>>(d_bgr, d_a, w, h);
    k_gauss5<<<grid, block>>>(d_a, d_b, w, h);
    k_sobel<<<grid, block>>>(d_b, d_a, w, h, params.gain);
    float* cur = d_a;
    float* nxt = d_b;
    for (int i = 0; i < params.thickness; ++i) {
        k_thicken<<<grid, block>>>(cur, nxt, w, h, params.boost);
        float* tmp = cur; cur = nxt; nxt = tmp;
    }
    k_overlay<<<grid, block>>>(d_bgr, cur, d_out, d_edges_u8, w, h,
                               params.color_bgr[0], params.color_bgr[1], params.color_bgr[2]);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(h_overlay, d_out, npix * 3, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_edges, d_edges_u8, npix, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaEventRecord(t1));
    CUDA_OK(cudaEventSynchronize(t1));

    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, t0, t1));
    cudaFree(d_bgr); cudaFree(d_out); cudaFree(d_edges_u8); cudaFree(d_a); cudaFree(d_b);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms;
}
