#include<cuda_runtime.h>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "../include/linear.cuh"
#include "../include/quantization.cuh"
#include "../include/gemm.cuh"
#include "../include/output.cuh"

#include <math.h>


int main(){
     int M = 512;
    int K = 512;
    int N = 512;

    float* h_input = (float*)malloc(M * K * sizeof(float));
    float* h_weights = (float*)malloc(K * N * sizeof(float));
    float* h_bias = (float*)malloc(N * sizeof(float));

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

    /// Intermediate buffers
    int8_t *d_q_input, *d_q_weights;
    int32_t *d_accum;

    cudaMalloc(&d_q_input, M*K*sizeof(int8_t));
    cudaMalloc(&d_q_weights, K*N*sizeof(int8_t));
    cudaMalloc(&d_accum, M*N*sizeof(int32_t));
///// Warmup iterations
    for(int i = 0; i < 10; i++) {
        quantize_cuda_device(d_input, d_q_input, input_scale, M*K);
        quantize_cuda_device(d_weights, d_q_weights, weight_scale, K*N);
    }

    cudaDeviceSynchronize();
///// Start measuring
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

   cudaEventRecord(start);

    for(int i = 0; i < 1000; i++) {
        quantize_cuda_device(d_input, d_q_input, input_scale, M*K);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float input_ms = 0.0f;
    cudaEventElapsedTime(&input_ms, start, stop);

    printf("Input quantization: %.6f ms\n", input_ms / 1000.0f);
    cudaEventRecord(start);

    for(int i = 0; i < 1000; i++) {
        quantize_cuda_device(d_weights, d_q_weights, weight_scale, K*N);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float weight_ms = 0.0f;
    cudaEventElapsedTime(&weight_ms, start, stop);

    printf("Weight quantization: %.6f ms\n", weight_ms / 1000.0f);

//// quantization done

//// GEMM part

// Warmup
for(int i = 0; i < 10; i++) {
    int8_gemm_cuda_device(
        d_q_input,
        d_q_weights,
        d_accum,
        M, N, K
    );
}

cudaDeviceSynchronize();

// Benchmark
cudaEventRecord(start);

    for(int i = 0; i < 1000; i++) {
        int8_gemm_cuda_device(
            d_q_input,
            d_q_weights,
            d_accum,
            M, N, K
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gemm_ms = 0.0f;
    cudaEventElapsedTime(&gemm_ms, start, stop);

    printf("INT8 GEMM average: %.6f ms\n", gemm_ms / 1000.0f);

    cudaError_t err = cudaGetLastError();

    if(err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }

////// Benchmark the output kernel
// Warmup
for (int i = 0; i < 10; i++) {
    output_cuda_device(
        d_accum,
        d_bias,
        d_output,
        input_scale * weight_scale,
        M, N
    );
}
cudaDeviceSynchronize();

// Benchmark
    cudaEventRecord(start);

    for(int i = 0; i < 1000; i++) {
        output_cuda_device(
        d_accum,
        d_bias,
        d_output,
        input_scale * weight_scale,
        M, N
    );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float output_ms = 0.0f;
    cudaEventElapsedTime(&output_ms, start, stop);

    printf("Output average: %.6f ms\n", output_ms / 1000.0f);

    cudaError_t err_out = cudaGetLastError();

    if(err_out != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err_out));
    }



    



    cudaEventDestroy(start);
    cudaEventDestroy(stop); 
    // Free allocated memory
    free(h_input);
    free(h_weights);
    free(h_bias);

    cudaFree(d_input);
    cudaFree(d_weights);
    cudaFree(d_bias);
    cudaFree(d_output);

    cudaFree(d_q_input);
    cudaFree(d_q_weights);
    cudaFree(d_accum);
    return 0;

}