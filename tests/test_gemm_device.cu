
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#include <limits.h>

#include "../include/gemm.cuh"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            printf("CUDA error: %s\n", cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                              \
        }                                                     \
    } while (0)

void test_gemm(int M, int N, int K)
{
    printf("\nTesting M=%d, N=%d, K=%d\n", M, N, K);

    int8_t* h_A = (int8_t*)malloc((size_t)M * K);
    int8_t* h_B = (int8_t*)malloc((size_t)K * N);
    int32_t* h_C = (int32_t*)malloc((size_t)M * N * sizeof(int32_t));

    int64_t* expected_C =
        (int64_t*)malloc((size_t)M * N * sizeof(int64_t));

    if (!h_A || !h_B || !h_C || !expected_C) {
        printf("Host allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // Generate deterministic random INT8 inputs.
    for (int i = 0; i < M * K; i++)
        h_A[i] = (int8_t)((rand() % 255) - 127);

    for (int i = 0; i < K * N; i++)
        h_B[i] = (int8_t)((rand() % 255) - 127);

    int8_t* d_A = nullptr;
    int8_t* d_B = nullptr;
    int32_t* d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)K * N));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A, (size_t)M * K, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B, (size_t)K * N, cudaMemcpyHostToDevice
    ));

    // Run custom CUDA GEMM.
    CUDA_CHECK(int8_gemm_cuda_device(d_A, d_B, d_C, M, N, K));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_C, d_C, (size_t)M * N * sizeof(int32_t),
        cudaMemcpyDeviceToHost
    ));

    // Independent CPU reference using INT64 accumulation.
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            int64_t sum = 0;

            for (int k = 0; k < K; k++) {
                sum += (int64_t)h_A[i * K + k] *
                       (int64_t)h_B[k * N + j];
            }

            expected_C[i * N + j] = sum;
        }
    }

    // Compare GPU and CPU results.
    int mismatches = 0;
    int64_t max_error = 0;

    for (int i = 0; i < M * N; i++) {

        int64_t error =
            llabs((int64_t)h_C[i] - expected_C[i]);

        if (error > max_error)
            max_error = error;

        if ((int64_t)h_C[i] != expected_C[i]) {
            mismatches++;

            if (mismatches <= 5) {
                printf(
                    "Mismatch at index %d: GPU=%d, CPU=%lld\n",
                    i,
                    h_C[i],
                    (long long)expected_C[i]
                );
            }
        }
    }

    printf("Mismatches: %d / %d\n", mismatches, M * N);
    printf("Maximum absolute error: %lld\n", (long long)max_error);

    if (mismatches == 0)
        printf("RESULT: PASSED\n");
    else
        printf("RESULT: FAILED\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    free(h_A);
    free(h_B);
    free(h_C);
    free(expected_C);
}

int main()
{
    srand(42);

    test_gemm(35, 47, 29);
    test_gemm(512, 512, 512);

    return 0;
}
