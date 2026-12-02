#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#include "include/gemm.cuh"
#define TILE_SIZE 4
__global__ void int8_gemm(
    const int8_t* A, const int8_t* B, int32_t* C,
    int M, int N, int K
)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int32_t sum = 0;
        for (int k = 0; k < K; ++k) {
            sum += static_cast<int32_t>(A[row * K + k]) * static_cast<int32_t>(B[k * N + col]);
        }
        C[row * N + col] = sum;
    }
}
///home/pinak/Documents/cuda_/pr/quantization/build

int main(){
    int M = 1024;
    int K = 1024;
    int N = 1024;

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
    int8_t *d_A, *d_B;
    int32_t *d_C;
    cudaMalloc(&d_A, M*K*sizeof(int8_t));
    cudaMalloc(&d_B, K*N*sizeof(int8_t));
    cudaMalloc(&d_C, M*N*sizeof(int32_t));

    cudaMemcpy(d_A, h_A, M*K*sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K*N*sizeof(int8_t), cudaMemcpyHostToDevice);

    dim3 blockSize(16, 16);
    dim3 gridSize((N + blockSize.x - 1) / blockSize.x, (M + blockSize.y - 1) / blockSize.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up kernel launch    
    int8_gemm<<<gridSize, blockSize>>>(d_A, d_B, d_C, M, N, K);
    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess)
    {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    } ;  
    cudaDeviceSynchronize();


    // Benchmarking the kernel execution time
    float milliseconds = 0;
    for (int i = 0; i < 10; i++)
    {
        int8_gemm<<<gridSize, blockSize>>>(
            d_A,
            d_B,
            d_C,
            M,
            N,
            K
        );
    }

    cudaDeviceSynchronize();

    cudaEventRecord(start);

    for (int i = 0; i < 100; i++)
    {
        int8_gemm<<<gridSize, blockSize>>>(
            d_A,
            d_B,
            d_C,
            M,
            N,
            K
        );
    }

    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf(
        "Average kernel time: %.3f ms\n",
        milliseconds / 100.0f
    );
    if (err != cudaSuccess)
    {
        printf("Kernel execution error: %s\n", cudaGetErrorString(err));
    };
    cudaMemcpy(h_C, d_C, M*N*sizeof(int32_t), cudaMemcpyDeviceToHost);


    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

}