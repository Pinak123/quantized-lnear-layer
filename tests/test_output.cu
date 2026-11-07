#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

#include "../include/output.cuh"

int main() {

    int M = 2;
    int N = 3;

    int32_t h_accum[] = {
        100, 200, 300,
        400, 500, 600
    };

    float h_bias[] = {
        1.0f, 2.0f, 3.0f
    };

    float h_output[6];

    float scale = 0.5f;

    int32_t* d_accum;
    float* d_bias;
    float* d_output;

    // Allocate GPU memory
    cudaMalloc(&d_accum, M * N * sizeof(int32_t));
    cudaMalloc(&d_bias, N * sizeof(float));
    cudaMalloc(&d_output, M * N * sizeof(float));

    // Copy inputs to GPU
    cudaMemcpy(d_accum, h_accum,
        M * N * sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaMemcpy(d_bias, h_bias,
        N * sizeof(float), cudaMemcpyHostToDevice);

    // Configure kernel
    dim3 threads(16, 16);
    dim3 blocks(
        (N + threads.x - 1) / threads.x,
        (M + threads.y - 1) / threads.y
    );

    // Launch kernel
    output_kernel<<<blocks, threads>>>(
        d_accum, d_bias, d_output, scale, M, N
    );

    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess) {
        printf("Launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        printf("Execution error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // Copy output back
    cudaMemcpy(h_output, d_output,
        M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Expected output
    float expected[] = {
        51, 102, 153,
        201, 252, 303
    };

    // Verify
    bool correct = true;

    for (int i = 0; i < M * N; i++) {

        printf("Output[%d] = %.2f | Expected = %.2f\n",
            i, h_output[i], expected[i]);

        if (fabsf(h_output[i] - expected[i]) > 1e-5f) {
            correct = false;
        }
    }

    printf("\n%s\n", correct ? "TEST PASSED!" : "TEST FAILED!");

    cudaFree(d_accum);
    cudaFree(d_bias);
    cudaFree(d_output);

    return correct ? 0 : 1;
}