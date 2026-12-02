#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// CPU-facing function
void quantize_cuda(
    const float* input,
    int8_t* output,
    float scale,
    int N
);

// GPU-facing function
cudaError_t quantize_cuda_device(
    const float* d_input,
    int8_t* d_output,
    float scale,
    int N
);

// CPU-facing function
void dequantize_cuda(
    const int8_t* input,
    float* output,
    float scale,
    int N
);

// GPU-facing function
cudaError_t dequantize_cuda_device(
    const int8_t* d_input,
    float* d_output,
    float scale,
    int N
);
