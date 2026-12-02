#include <stdio.h>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <stdio.h>


#include "../include/linear.cuh"
#include "../include/quantization.cuh"
#include "../include/gemm.cuh"
#include "../include/output.cuh"


cudaError_t quantized_linear_cuda_device(
    const float* d_input,
    const float* d_weights,
    const float* d_bias,
    float* d_output,
    int M, int N, int K,
    float input_scale,
    float weight_scale
)
{
    if (!d_input || !d_weights || !d_bias || !d_output ||
        M <= 0 || N <= 0 || K <= 0 ||
        !std::isfinite(input_scale) || input_scale <= 0.0f ||
        !std::isfinite(weight_scale) || weight_scale <= 0.0f)
    {
        return cudaErrorInvalidValue;
    }

    int8_t* d_q_input = nullptr;
    int8_t* d_q_weights = nullptr;
    int32_t* d_accum = nullptr;

    cudaError_t err = cudaSuccess;

    err = cudaMalloc(
        (void**)&d_q_input,
        (size_t)M * K * sizeof(int8_t)
    );
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(
        (void**)&d_q_weights,
        (size_t)K * N * sizeof(int8_t)
    );
    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(
        (void**)&d_accum,
        (size_t)M * N * sizeof(int32_t)
    );
    if (err != cudaSuccess) goto cleanup;

    err = quantize_cuda_device(
        d_input, d_q_input, input_scale, M * K
    );
    if (err != cudaSuccess) goto cleanup;

    err = quantize_cuda_device(
        d_weights, d_q_weights, weight_scale, K * N
    );
    if (err != cudaSuccess) goto cleanup;

    err = int8_gemm_cuda_device(
        d_q_input, d_q_weights, d_accum, M, N, K
    );
    if (err != cudaSuccess) goto cleanup;

    err = output_cuda_device(
        d_accum,
        d_bias,
        d_output,
        input_scale * weight_scale,
        M, N
    );
    if (err != cudaSuccess) goto cleanup;

    // Catch asynchronous kernel execution errors.
    err = cudaDeviceSynchronize();

cleanup:
    if (d_q_input) cudaFree(d_q_input);
    if (d_q_weights) cudaFree(d_q_weights);
    if (d_accum) cudaFree(d_accum);

    return err;
}
