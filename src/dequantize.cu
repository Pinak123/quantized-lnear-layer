#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>


__global__ void dequantize_kernel(
    const int8_t* input,
    float* output,
    float scale,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = static_cast<float>(input[idx]) * scale;
    }
}


void dequantize_cuda_device(
    const int8_t* d_input,
    float* d_output,
    float scale,
    int N
) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    dequantize_kernel<<<blocks, threads>>>(
        d_input,
        d_output,
        scale,
        N
    );
}
void dequantize_cuda(
    const int8_t* h_input,
    float* h_output,
    float scale,
    int N
) {
    int8_t* d_input;
    float* d_output;

    cudaMalloc(&d_input, N * sizeof(int8_t));
    cudaMalloc(&d_output, N * sizeof(float));

    cudaMemcpy(d_input, h_input, N * sizeof(int8_t), cudaMemcpyHostToDevice);

    dequantize_cuda_device(d_input, d_output, scale, N);

    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}