#include<cuda_runtime.h>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "../include/linear.cuh"
#include <math.h>


int main(){
    int M = 512;
    int K = 512;
    int N = 512;
    float* h_input = (float*)malloc(M * K * sizeof(float));
    float* h_weights = (float*)malloc(K * N * sizeof(float));
    float* h_bias = (float*)malloc(N * sizeof(float));
    float* h_output = (float*)malloc(M * N * sizeof(float));

    for(int i = 0; i < M*K; i++) {
    h_input[i] = (float)(i % 10) * 0.1f;
    }

    for(int i = 0; i < K*N; i++) {
        h_weights[i] = (float)(i % 7) * 0.1f;
    }

    for(int i = 0; i < N; i++) {
        h_bias[i] = 0.1f;
    }

    float *d_input, *d_weights, *d_bias, *d_output;

    cudaMalloc(&d_input, M*K*sizeof(float));
    cudaMalloc(&d_weights, K*N*sizeof(float));
    cudaMalloc(&d_bias, N*sizeof(float));
    cudaMalloc(&d_output, M*N*sizeof(float));
    //copyyting the memory
    cudaMemcpy(d_input, h_input, M*K*sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_weights, h_weights, K*N*sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_bias, h_bias, N*sizeof(float), cudaMemcpyHostToDevice);

    float max_input = 0.0f;
    float max_weight = 0.0f;

    for(int i = 0; i < M*K; i++) {
        max_input = fmaxf(max_input, fabsf(h_input[i]));
    }

    for(int i = 0; i < K*N; i++) {
        max_weight = fmaxf(max_weight, fabsf(h_weights[i]));
    }

    float input_scale = max_input / 127.0f;
    float weight_scale = max_weight / 127.0f;

    for(int i = 0; i < 10; i++) {
    quantized_linear_cuda_device(
        d_input, d_weights, d_bias, d_output,
        M, N, K, input_scale, weight_scale
    );
    }
    cudaError_t err = cudaDeviceSynchronize();

    if(err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    for(int i = 0; i < 100; i++) {
        quantized_linear_cuda_device(
            d_input, d_weights, d_bias, d_output,
            M, N, K, input_scale, weight_scale
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0.0f;

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Total time: %f ms\n", milliseconds);
    printf("Average time: %f ms\n", milliseconds / 100.0f);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Free allocated memory
    free(h_input);
    free(h_weights);
    free(h_bias);
    free(h_output);

    cudaFree(d_input);
    cudaFree(d_weights);
    cudaFree(d_bias);
    cudaFree(d_output);
    return 0;

}