#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#define TILE_SIZE 32

__global__ void int8_gemm(
    const int8_t* A,
    const int8_t* B,
    int32_t* C,
    int M,
    int N,
    int K
);

// CPU-facing
cudaError_t int8_gemm_cuda(
    const int8_t* A,
    const int8_t* B,
    int32_t* C,
    int M,
    int N,
    int K
);

// GPU-facing
cudaError_t int8_gemm_cuda_device(
    const int8_t* d_A,
    const int8_t* d_B,
    int32_t* d_C,
    int M,
    int N,
    int K
);