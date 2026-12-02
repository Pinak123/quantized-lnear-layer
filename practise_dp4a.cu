
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

__global__ void dp4a_test(int32_t* output)
{
    int32_t a = 0;
    int32_t b = 0;

    // A = [12, -5, 7, 3]
    a |= (int32_t)(uint8_t)12;
    a |= (int32_t)(uint8_t)-5 << 8;
    a |= (int32_t)(uint8_t)7 << 16;
    a |= (int32_t)(uint8_t)3 << 24;

    // B = [2, 4, -3, 5]
    b |= (int32_t)(uint8_t)2;
    b |= (int32_t)(uint8_t)4 << 8;
    b |= (int32_t)(uint8_t)-3 << 16;
    b |= (int32_t)(uint8_t)5 << 24;

    int32_t accumulator = 0;

    accumulator = __dp4a(a, b, accumulator);

    output[0] = accumulator;
}

int main()
{
    int32_t* d_output;
    int32_t h_output = 0;

    cudaMalloc(&d_output, sizeof(int32_t));

    dp4a_test<<<1, 1>>>(d_output);

    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_output);
        return 1;
    }

    cudaMemcpy(&h_output, d_output, sizeof(int32_t),
               cudaMemcpyDeviceToHost);

    printf("DP4A result: %d\n", h_output);

    cudaFree(d_output);

    return 0;
}
