#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include<stdio.h>
#include "../include/linear.cuh"
#include <cmath>
#include <algorithm>


int main(){
    int M = 2;
    int K = 3;
    int N = 4;

    float h_input[] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    };

    float h_weights[] = {
        1.0f, 2.0f, 1.0f, 0.5f,
        2.0f, 1.0f, 0.5f, 1.0f,
        1.0f, 0.5f, 2.0f, 1.0f
    };

    float h_bias[] = {1.0f, 2.0f, 1.0f, 0.0f};
    float *h_output = (float*)malloc(M * N * sizeof(float));

    if (!h_output) {
        printf("Host allocation failed\n");
        return 1;
    }

    // Initallizing the device inputs and weights
    float *d_input , *d_weights , *d_bias , *d_output;
    cudaMalloc(&d_input ,sizeof(h_input) );
    cudaMalloc(&d_weights ,sizeof(h_weights) );
    cudaMalloc(&d_bias ,sizeof(h_bias) );
    cudaMalloc(&d_output, M * N * sizeof(float));
    //copyyting the memory
    
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weights, h_weights, sizeof(h_weights), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias, sizeof(h_bias), cudaMemcpyHostToDevice);
    


    float input_scale = 6.0f / 127.0f;
    float weight_scale = 2.0f / 127.0f;
    cudaError_t err = quantized_linear_cuda_device(
      d_input,
      d_weights,
      d_bias,
      d_output,
      M,
      N,
      K,
      input_scale,
      weight_scale
    );  
    if (err != cudaSuccess) {
        printf("Quantized linear operation failed: %s\n", cudaGetErrorString(err));
        free(h_output);
        cudaFree(d_input);
        cudaFree(d_weights);
        cudaFree(d_bias);
        cudaFree(d_output);
        return 1;
    }
    // Copying the results back to the host
    cudaMemcpy(h_output , d_output , M*N*sizeof(float) , cudaMemcpyDeviceToHost);
    printf("Quantized Linear Output:\n");

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%8.4f ", h_output[i * N + j]);
        }
        printf("\n");
    }

    // Creating the cpu refrence 
    int8_t q_input[M * K];
    int8_t q_weights[K * N];

    int32_t cpu_accum[M * N];
    float cpu_output[M * N];
    for (int i=0 ; i< M ; i++){
        for (int j=0 ; j<K ; j++){
            int q = (int)std::nearbyint(h_input[i*K + j] / input_scale);

            q = std::max(-128, std::min(127, q));

            q_input[i*K + j] = (int8_t)q;
        }
    }
    for (int i=0 ; i< K ; i++){
        for (int j=0 ; j<N ; j++){
            int w = (int)std::nearbyint(h_weights[i*N + j] / weight_scale);
            w = std::max(-128, std::min(127, w));

            q_weights[i*N + j] = (int8_t)w;

        }
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            cpu_accum[i*N + j] = 0;

            for (int k = 0; k < K; k++) {
                cpu_accum[i*N + j] +=
                    (int32_t)q_input[i*K + k] *
                    (int32_t)q_weights[k*N + j];
            }
        }
    }
    float output_scale = input_scale * weight_scale;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            cpu_output[i*N + j] =
                cpu_accum[i*N + j] * output_scale + h_bias[j];
        }
    }


    float max_error = 0.0f;

    printf("\nCPU Quantized Reference:\n");

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%8.4f ", cpu_output[i*N + j]);
        }
        printf("\n");
    }

    for (int i = 0; i < M*N; i++) {
        float error = std::abs(cpu_output[i] - h_output[i]);

        if (error > max_error)
            max_error = error;
    }

    printf("\nMaximum CPU-GPU error: %.8f\n", max_error);
    ///////////
    // making the fp32 refrence
    float fp32_output[M*N];

    for(int i = 0; i < M; i++) {
        for(int j = 0; j < N; j++) {
            float sum = 0.0f;

            for(int k = 0; k < K; k++) {
                sum += h_input[i*K+k] * h_weights[k*N+j];
            }

            fp32_output[i*N+j] = sum + h_bias[j];
        }
    }
    // Calulate the maximum abs error
    float max_error2 = 0.0f;
    float total_error = 0.0f;

    for(int i = 0; i < M*N; i++) {

        float error = std::abs(fp32_output[i] - h_output[i]);

        if(error > max_error2) {
            max_error2 = error;
        }

        total_error += error;
    }

    float mae = total_error / (M*N);

    printf("\nFP32 Reference vs Quantized CUDA:\n");
    printf("Maximum Absolute Error: %.8f\n", max_error2);
    printf("Mean Absolute Error:    %.8f\n", mae);
    free(h_output);

    cudaFree(d_input);
    cudaFree(d_weights) ;
    cudaFree(d_bias);   
    cudaFree(d_output);

    return 0;
}