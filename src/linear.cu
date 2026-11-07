#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <stdio.h>


#include "../include/linear.cuh"
#include "../include/quantization.cuh"
#include "../include/gemm.cuh"
#include "../include/output.cuh"


void quantized_linear_cuda_device(
    const float* d_input,
    const float* d_weights,
    const float* d_bias,
    float* d_output,
    int M,
    int N,
    int K,
    float input_scale,
    float weight_scale
)
{
    int8_t *d_q_input;
    int8_t *d_q_weights;
    int32_t *d_accum;
    // Allocating the memory on the device
    cudaError_t err = cudaMalloc(
        (void**)&d_q_input,
        M * K * sizeof(int8_t)
    );
    if (err != cudaSuccess) {
        printf("Allocation failed: %s\n", cudaGetErrorString(err));
        return;
    }

    cudaError_t err2 = cudaMalloc(&d_q_weights , K*N*sizeof(int8_t));
    if (err2 != cudaSuccess) {
        cudaFree(d_q_input);
        printf("Allocation failed: %s\n", cudaGetErrorString(err2));
        return;
    }

    cudaError_t err3 = cudaMalloc(&d_accum , M*N*sizeof(int32_t));
    if (err3 != cudaSuccess) {
        cudaFree(d_q_input);
        cudaFree(d_q_weights);
        printf("Allocation failed: %s\n", cudaGetErrorString(err3));
        return;
    }


    // Quantize input: FP32 -> INT8
    quantize_cuda_device(
        d_input,
        d_q_input,
        input_scale,
        M * K
    );

    // Quantize weights: FP32 -> INT8
    quantize_cuda_device(
        d_weights,
        d_q_weights,
        weight_scale,
        K * N
    );
    // INT8 GEMM: [M,K] x [K,N] -> [M,N]
    int8_gemm_cuda_device(
           d_q_input,
           d_q_weights,
           d_accum,
           M,
           N,
           K
    );
    float output_scale = input_scale * weight_scale;
    output_cuda_device(
        d_accum,
        d_bias,
        d_output,
        output_scale,
        M,
        N
    );



    cudaFree(d_q_input);
    cudaFree(d_q_weights);
    cudaFree(d_accum);
}
