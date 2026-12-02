#pragma once

#include <cuda_runtime.h>
#include <cstdint>

cudaError_t quantized_linear_cuda_device(
    const float* d_input,
    const float* d_weights,
    const float* d_bias,
    float* d_output,
    int M,
    int N,
    int K,
    float input_scale,
    float weight_scale
);
