
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

__global__ void output_kernel(
    const int32_t* accum,
    const float* bias,
    float* output,
    float scale,
    int M,
    int N
);

cudaError_t output_cuda_device(
    const int32_t* d_accum,
    const float* d_bias,
    float* d_output,
    float scale,
    int M,
    int N
);
