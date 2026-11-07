    #include<cuda_runtime.h>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>

#define TILE_SIZE 32
#include "../include/gemm.cuh"

int main(){
    int M = 35;
    int N = 47;
    int K = 29;

    // Allocate memory for matrices A, B, and C
    int8_t *h_A = (int8_t*)malloc(M * K * sizeof(int8_t));
    int8_t *h_B = (int8_t*)malloc(K * N * sizeof(int8_t));
    int32_t *h_C = (int32_t*)malloc(M * N * sizeof(int32_t));
        for (int i = 0; i < M * K; i++)
    {
        h_A[i] = (int8_t)((i % 10) - 5);
    }

    for (int i = 0; i < K * N; i++)
    {
        h_B[i] = (int8_t)((i % 10) - 5);
    }
    int8_gemm_cuda(h_A, h_B, h_C, M, N, K);
    // calculate expected result on CPU
    int32_t *expected_C = (int32_t*)malloc(M * N * sizeof(int32_t));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            expected_C[i * N + j] = 0;
            for (int k = 0; k < K; k++) {
                expected_C[i * N + j] += h_A[i * K + k] * h_B[k * N + j];
            }
        }
    }
     // compare GPU result with CPU result
    bool match = true;
    for (int i = 0; i < M * N; i++) {
        if (h_C[i] != expected_C[i]) {
            match = false;
            printf("Mismatch at index %d: GPU result = %d, CPU result = %d\n", i, h_C[i], expected_C[i]);
            break;  
        }

    }
    if (match) {
        printf("Test passed: GPU result matches CPU result.\n");
    } else {
        printf("Test failed: GPU result does not match CPU result.\n");
    }
    // Free allocated memory
    free(h_A);
    free(h_B);
    free(h_C);  
    free(expected_C);

    return match ? 0 : 1;

}