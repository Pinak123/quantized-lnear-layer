#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#include "../include/quantization.cuh"

__global__ void quantize_kernel(const float* input, int8_t* output, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float scaled_value = input[idx] / scale;
        // Clamp the value to the range of int8_t
        int q = __float2int_rn(scaled_value);
        q = max(-128, min(127, q));
        output[idx] = static_cast<int8_t>(q);
    }
}


cudaError_t quantize_cuda_device(const float* input, int8_t* output, float scale, int size) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;
    quantize_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, scale, size);
    return cudaGetLastError();
}

void quantize_cuda(const float* input, int8_t* output, float scale, int size) {

    float* d_input;
    int8_t* d_output;
    cudaMalloc(&d_input, size * sizeof(float));
    cudaMalloc(&d_output, size * sizeof(int8_t));
    cudaMemcpy(d_input, input, size * sizeof(float), cudaMemcpyHostToDevice);   

    quantize_cuda_device(d_input, d_output, scale, size);

    cudaMemcpy(output, d_output, size * sizeof(int8_t), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}