#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#include "../include/output.cuh"


__global__ void output_kernel(
    const int32_t* accum,
    const float* bias,
    float* output,
    float scale,
    int M,
    int N
)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int index = row * N + col;
        float scaled_value = static_cast<float>(accum[index]) * scale;
        output[index] = scaled_value + bias[col];
    };

}

// Gpu facing launch function 

cudaError_t output_cuda_device(
    const int32_t* d_accum,
    const float* d_bias,
    float* d_output,
    float scale,
    int M,
    int N
) {
    dim3 block(16, 16);

    dim3 grid(
        (N + block.x - 1) / block.x,
        (M + block.y - 1) / block.y
    );

    output_kernel<<<grid, block>>>(
        d_accum,
        d_bias,
        d_output,
        scale,
        M,
        N
    );
    return cudaGetLastError();
}

